"""Check the frame coverage of a V8 shot-prompt file."""

from fractions import Fraction
import json
from pathlib import Path
import sys


def check(data):
    source=data["source"]
    if not (source["frame_count"]>0 and Fraction(source["rate"])>0
            and source["width"]>0 and source["height"]>0 and len(source["sha256"])==64):
        raise ValueError("Invalid source metadata")
    int(source["sha256"],16)
    if not data["overall_prompt"].strip():
        raise ValueError("Missing full-video prompt")
    previous_end=0
    ids=set()
    for shot in data["shots"]:
        lo,hi=shot["start"],shot["end"]
        if lo!=previous_end or not lo<hi<=source["frame_count"]:
            raise ValueError(f"Incorrect range for {shot['id']}")
        if shot["id"] in ids or not shot["prompt"].strip():
            raise ValueError(f"Duplicate id or empty prompt for {shot['id']}")
        if not shot["camera_motion"].strip() or not isinstance(shot["actor_actions"],list):
            raise ValueError(f"Missing camera motion or character observations for {shot['id']}")
        if not all(o["description"].strip() for o in shot["actor_actions"]+shot["scene_objects"]):
            raise ValueError(f"Empty character or set detail for {shot['id']}")
        frames=[beat["frame"] for beat in shot["beats"]]
        if not frames or frames!=sorted(set(frames)) or (frames[0],frames[-1])!=(lo,hi-1):
            raise ValueError(f"Missing opening or ending beat for {shot['id']}")
        if not all(beat["description"].strip() for beat in shot["beats"]):
            raise ValueError(f"Empty beat for {shot['id']}")
        ids.add(shot["id"])
        previous_end=hi
    if previous_end!=source["frame_count"]:
        raise ValueError("Shot prompts do not cover the last source frame")
    return len(ids),previous_end


if __name__=="__main__":
    file=Path(sys.argv[1])
    print(*check(json.loads(file.read_text(encoding="utf-8"))))
