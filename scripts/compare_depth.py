"""Render a synchronized four-panel source, depth, V8, and V8.1 comparison."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from compare_video import audio_hashes, probe, sha, video


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","plan","depth","baseline","update","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--font",default="/mnt/c/Windows/Fonts/msyh.ttc")
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text(encoding="utf-8"))
    src=plan["source"]
    n=src["frame_count"]
    rate=Fraction(src["rate"])
    depth=json.loads((args.depth/"manifest.json").read_text(encoding="utf-8"))
    assert depth["depth_frames"]==n and depth["source"]["sha256"]==src["sha256"]==sha(args.source)
    streams=probe(args.source)
    master=video(streams)
    assert n==int(master["nb_read_frames"]) and rate==Fraction(master["avg_frame_rate"])
    audio=audio_hashes(args.source,streams)
    inputs=[("depth",args.depth/"png","depth_%04d.png"),("baseline",args.baseline,"v8_%04d.png"),
            ("update",args.update,"v8_%04d.png")]
    for label,folder,pattern in inputs:
        assert sum((folder/(pattern%i)).is_file() for i in range(1,n+1))==n,label
    args.out.mkdir(parents=True,exist_ok=True)
    reports={}
    width=576
    height=2*round(width*src["height"]/src["width"]/2)
    timebase=f"{rate.denominator}/{rate.numerator}"
    ff=["ffmpeg","-v","error","-y","-i",str(args.source)]
    for _,folder,pattern in inputs:
        ff+=["-framerate",str(rate),"-start_number","1","-i",str(folder/pattern)]
    labels=["原片","相对深度（暖近冷远）","V8","V8.1 深度辅助"]
    nodes=[]
    for i,name in enumerate(labels):
        cmd=f"[{i}:v]scale={width}:{height}:flags=lanczos,setsar=1,settb={timebase},setpts=N"
        cmd+=f",pad={width}:{height+36}:0:36:color=0x161e2b"
        if Path(args.font).is_file():
            cmd+=f",drawtext=fontfile='{args.font}':text='{name}':fontsize=19:fontcolor=white:x=10:y=7"
        nodes.append(cmd+f"[c{i}]")
    nodes.append("[c0][c1][c2][c3]hstack=inputs=4:shortest=1[v]")
    for name,mapping in (
        ("全片四栏对比.mp4",["-filter_complex_threads","4","-filter_complex",";".join(nodes),"-map","[v]"]),
        ("相对深度全片.mp4",["-map","1:v"]),
        ("V8.1重建全片.mp4",["-map","3:v"]),
    ):
        file=args.out/name
        temp=file.with_suffix(".part.mp4")
        subprocess.run([*ff,*mapping,"-map","0:a?","-c:v","libx264","-pix_fmt","yuv420p","-threads","6",
                        "-preset","fast","-crf","18","-c:a","copy","-movflags","+faststart",str(temp)],check=True)
        actual=probe(temp)
        info=video(actual)
        assert int(info["nb_read_frames"])==n and Fraction(info["avg_frame_rate"])==rate,name
        assert audio_hashes(temp,actual)==audio,name
        temp.replace(file)
        reports[name]={"frames":n,"rate":str(rate),"width":info["width"],"height":info["height"],
                       "audio_streams":len(audio),"original_audio_verified":True,"sha256":sha(file)}
        print("VIDEO VERIFIED",name,n,flush=True)
    data={"source":src,"prompt_sha256":sha(args.plan),"depth":depth,"videos":reports}
    (args.out/"视频核验.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
