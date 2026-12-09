"""One ordered RabbitMQ consumer for the Leolani tenant; publish native EMISSOR text signals."""
import io
import json
import logging
import os
import socket
import ssl
import subprocess
import time
import uuid
import wave
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests
from kombu import Connection, Consumer, Exchange, Producer, Queue
from kombu.entity import binding
from PIL import Image

from cltl.combot.event.emissor import MEN, SIG, TextSignalEvent
from cltl.combot.infra.event.api import Event, PAYLOAD
from cltl.combot.infra.time_util import timestamp_now
from emissor.representation.scenario import TextSignal
from emissor.representation.util import marshal, register_type_var

from . import vision
from .session import Session, load_agent, read_json, recorded_tenant, safe_id, save_json
from .speech import WhisperScorer, is_silence
from .voice import speak_windows

LOG = logging.getLogger(__name__)
IMAGE = "cltl.topic.image"
TEXT = "cltl.topic.text_in"
OUTPUT = "cltl.topic.text_out"
MIC = "cltl.topic.microphone"

for variable in (PAYLOAD, SIG, MEN):
    register_type_var(variable)


def utterance(sid, tenant, text, signal_id, *, agent=True):
    now = timestamp_now()
    signal = TextSignal.for_scenario(sid, now, now, None, text, signal_id=signal_id)
    payload = (TextSignalEvent.for_agent if agent else TextSignalEvent.for_speaker)(signal)
    event = Event.with_tenant(Event.for_scenario_payload(sid, payload), tenant)
    return json.loads(marshal(event, cls=Event))


class Media:
    def __init__(self):
        self.ui = os.getenv("CLTL_CHATUI_URL", "http://localhost:8003/chatui").rstrip("/")
        self.storage = os.environ["CLTL_STORAGE_URL"].rstrip("/")
        self.chat_id = os.getenv("PARTB_CHAT_ID")
        self.http = requests.Session()

    def photo(self, sid, signal_id):
        # The camera publishes the same signal type on the same topic. Only the
        # ChatUI's upload store can return a user-selected image by this ID.
        if self.chat_id:
            chat_id = self.chat_id
        else:
            current = self.http.get(self.ui + "/chat/current", timeout=5, allow_redirects=False)
            if current.status_code != 200:
                raise RuntimeError("Set PARTB_CHAT_ID to the active chat ID")
            chat = current.json()
            if chat["scenario_id"] != sid:
                return None
            chat_id = chat["id"]
        result = self.http.get(f"{self.ui}/chat/{quote(chat_id, safe='')}/image/{safe_id(signal_id)}",
                               timeout=15)
        if result.status_code == 404:
            return None
        result.raise_for_status()
        with Image.open(io.BytesIO(result.content)) as pixels:
            return vision.jpeg(pixels)

    def audio(self, segments):
        if isinstance(segments, dict):
            segments = [segments]
        if not segments:
            raise ValueError("Missing ASR audio segments")
        chunks = []
        sample_rate = None
        for segment in segments:
            ref = safe_id(segment["container_id"])
            start, stop = int(segment["start"]), int(segment["stop"])
            if not 0 <= start < stop:
                raise ValueError("Empty ASR audio segment")
            response = self.http.get(f"{self.storage}/audio/{ref}",
                                     params={"offset": start, "length": stop-start}, timeout=15)
            response.raise_for_status()
            media, *params = response.headers["Content-Type"].split(";")
            if media.strip().lower() != "audio/l16":
                raise ValueError("Expected Leolani PCM audio")
            props = dict(p.strip().split("=", 1) for p in params if "=" in p)
            rate, channels = int(props["rate"]), int(props["channels"])
            if sample_rate is not None and rate != sample_rate:
                raise ValueError("Segments have incompatible sample rates")
            sample_rate = rate
            data = np.frombuffer(response.content, dtype="<i2").reshape(-1, channels)
            if len(data) < stop-start:
                raise ValueError("Audio segment incomplete")
            chunks.append(data[:stop-start].mean(axis=1).astype("<i2").tobytes())
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(b"".join(chunks))
        buf.seek(0)
        return buf


class Bridge:
    def __init__(self, root, tenant, agent_spec, mode, media, scorer, analyzer=vision.analyze):
        self.root, self.tenant = Path(root), tenant
        self.spec, self.mode = agent_spec, mode
        self.factory = load_agent(agent_spec)
        self.media, self.scorer, self.analyze = media, scorer, analyzer
        self.sessions = {}

    def handle(self, topic, event, publish):
        metadata, payload = event["metadata"], event["payload"]
        if metadata.get("tenant") != self.tenant:
            return
        signal = payload["signal"]
        sid = safe_id(signal["time"]["container_id"])
        if metadata.get("scenario_id") not in (None, sid):
            raise ValueError("Conflicting scenario IDs")
        signal_id = safe_id(signal["id"])
        if topic == OUTPUT or (topic == MIC and payload["type"] == "AudioSignalStopped"):
            self._capture(sid, signal, "text" if topic == OUTPUT else "audio")
            return
        if topic == TEXT:
            self._capture(sid, signal, "text")
        session = self.sessions.get(sid)
        if session is None and (self.root / sid / "session.json").exists():
            session = self._session(sid)
        if session:
            self._publish_pending(session.checkpoint, session.data, publish)
            if signal_id in session.seen or session.data["reply"]["finished"]:
                return
        if topic == IMAGE and payload["type"] == "ImageSignalEvent":
            picture = self.media.photo(sid, signal_id)
            if picture is None:
                return
            self._capture(sid, signal, "image")
            seed = self.analyze(signal_id, picture)
            session = self._session(sid)
            session.record(signal_id, "photo", asdict(seed))
        elif topic == TEXT and payload["type"] in ("TextSignalEvent", "AsrTextSignalEvent"):
            if session is None:
                return  # The platform owns setup/consent before the first photo.
            speech = self.scorer.from_event(payload, self.media.audio)
            if is_silence(speech):
                LOG.info("Ignoring spoken %r: silence or the robot's own voice, not an answer", speech.text)
                return
            segments = payload.get("audio_segment", [])
            if isinstance(segments, dict):
                segments = [segments]
            session.turn(signal_id, speech, segments)
        else:
            return
        self._publish_pending(session.checkpoint, session.data, publish)

    def recover_pending(self, publish):
        for checkpoint in self.root.glob("*/session.json"):
            try:
                data = read_json(checkpoint)
            except (OSError, ValueError) as error:
                LOG.warning("Could not read checkpoint %s (%s)", checkpoint, type(error).__name__)
                continue
            if ((data["mode"], data["agent"]) == (self.mode, self.spec)
                    and any(not row["published"] for row in data["inputs"])
                    and recorded_tenant(data) == self.tenant):
                self._publish_pending(checkpoint, data, publish)

    def _publish_pending(self, checkpoint, data, publish):
        for row in data["inputs"]:
            if row["published"]:
                continue
            if reply := row["reply"]["text"]:
                if "outgoing" not in row:
                    sid, signal_id = data["scenario_id"], row["signal_id"]
                    reply_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"part-b:{self.tenant}:{sid}:{signal_id}"))
                    row["outgoing"] = utterance(sid, self.tenant, reply, reply_id)
                    save_json(checkpoint, data)
                publish(row["outgoing"])
            row["published"] = True
            save_json(checkpoint, data)

    def _capture(self, sid, signal, modality):
        # Retain exact wire signals so an incomplete recorder index can be
        # recovered from the bus, together with the recorder's own media.
        path = self.root / sid / "captures" / modality / (safe_id(signal["id"]) + ".json")
        if not path.exists():
            save_json(path, signal)

    def _session(self, sid):
        if sid not in self.sessions:
            self.sessions[sid] = Session(self.root, sid, self.factory, self.mode, self.spec, self.tenant)
        return self.sessions[sid]


def input_queue(exchange, tenant):
    # SURF tenant accounts may configure only broker-named queues.
    return Queue("", bindings=[
        binding(exchange, routing_key=f"{topic}.{tenant}") for topic in (TEXT, IMAGE, OUTPUT, MIC)],
        durable=False, auto_delete=True, exclusive=True)


def run(args):
    broker = os.environ["CLTL_AMQP_URL"]
    tenant = safe_id(os.environ["CLTL_TENANT"])
    if args.mode == "live" and args.agent == "part_b.example_agent:PhotoAgent":
        raise ValueError("Select Part A's agent factory for a live run")
    bridge = Bridge(args.runs, tenant, args.agent, args.mode, Media(), WhisperScorer())
    if args.windows_voice and os.name != "nt":
        raise ValueError("--windows-voice requires Windows")
    exchange = Exchange("cltl.combot", type="topic")
    queue = input_queue(exchange, tenant)
    tls = {"cert_reqs": ssl.CERT_REQUIRED} if broker.startswith("amqps:") else False
    with Connection(broker, ssl=tls, transport_options={"confirm_publish": True}) as conn:
        producer = Producer(conn)
        def publish(event):
            producer.publish(event, exchange=exchange, routing_key=f"{OUTPUT}.{tenant}",
                             serializer="json", declare=[exchange], retry=True)
            if args.windows_voice:
                try:
                    speak_windows(event["payload"]["signal"]["text"])
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    LOG.error("Local Windows voice failed (%s); reply delivered on text_out", type(error).__name__)

        def receive(body, msg):
            topic = msg.delivery_info["routing_key"].removesuffix("." + tenant)
            try:
                bridge.handle(topic, body, publish)
            except Exception as error:
                # Restore from the last durable input before redelivery.
                bridge.sessions.clear()
                LOG.error("Processing %s failed (%s); event %s", topic, type(error).__name__, body.get("id"))
                if not msg.delivery_info.get("redelivered"):
                    time.sleep(0.5)
                    msg.reject(requeue=True)
                else:
                    LOG.error("Input failed twice; resubmit this input after fixing its dependency")
                    msg.reject(requeue=False)
            else:
                msg.ack()

        with Consumer(conn, queues=[queue], callbacks=[receive], accept=["application/json"], prefetch_count=1):
            bridge.recover_pending(publish)
            LOG.info("Listening for photos and speech on tenant %s", tenant)
            while True:
                try:
                    conn.drain_events(timeout=1)
                except socket.timeout:
                    pass
