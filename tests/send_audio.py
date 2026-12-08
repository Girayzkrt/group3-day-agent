"""Feed a WAV through the local Leolani microphone topic during a rehearsal.

Run from the repo root: python -m tests.send_audio PATH.wav SCENARIO_ID
"""
import argparse
import json
import os
import time
import uuid

import numpy as np
import requests
from faster_whisper.audio import decode_audio
from kombu import Connection, Exchange, Producer

from cltl.combot.event.emissor import AudioSignalStarted, AudioSignalStopped
from emissor.representation.scenario import AudioSignal
from part_b.robot import Event, marshal, timestamp_now


def send(path, sid):
    tenant = os.environ["CLTL_TENANT"]
    storage = os.environ["CLTL_STORAGE_URL"].rstrip("/")
    if not storage.startswith(("http://localhost:", "http://127.0.0.1:")):
        raise ValueError("This rehearsal fixture requires a local storage service")
    rate, frame = 16000, 480
    samples = np.concatenate((np.zeros(rate // 2), decode_audio(str(path)), np.zeros(rate * 2)))
    samples = np.pad(samples, (0, -len(samples) % frame))
    pcm = (samples.clip(-1, 1) * 32767).astype("<i2").tobytes()
    uid = str(uuid.uuid4())
    response = requests.put(f"{storage}/audio/{uid}", data=pcm, timeout=15,
                            headers={"Content-Type": f"audio/L16;rate={rate};channels=1;frame_size={frame}"})
    response.raise_for_status()
    exchange = Exchange("cltl.combot", type="topic")
    start = timestamp_now()
    with Connection(os.environ["CLTL_AMQP_URL"]) as connection:
        for cls, length, end in [(AudioSignalStarted, None, None),
                                 (AudioSignalStopped, len(samples), start + len(samples)*1000//rate)]:
            sig = AudioSignal.for_scenario(sid, start, end, "cltl-storage:audio/" + uid,
                                           length, 1, signal_id=uid)
            event = Event.with_tenant(Event.for_scenario_payload(sid, cls.create(sig)), tenant)
            Producer(connection).publish(json.loads(marshal(event, cls=Event)), exchange=exchange,
                                         routing_key="cltl.topic.microphone." + tenant, serializer="json")
            if end is None:
                time.sleep(1)
    return uid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("scenario_id")
    args = parser.parse_args()
    print(send(args.wav, args.scenario_id))
