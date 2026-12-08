"""Encode full-length Blender frames and a synchronized, source-audio comparison."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess


def probe(file):
    result=subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams",
                                    "-of","json",str(file)],text=True)
    return json.loads(result)["streams"]


def video(streams):
    return next(item for item in streams if item["codec_type"]=="video")


def audio_hashes(file,streams):
    return [
        subprocess.check_output(["ffmpeg","-v","error","-i",str(file),"-map",f"0:{s['index']}",
                                 "-c:a","copy","-f","hash","-hash","sha256","-"],text=True).strip()
        for s in streams if s["codec_type"]=="audio"
    ]


def sha(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("prompts",type=Path)
    parser.add_argument("frames",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--font",default="/mnt/c/Windows/Fonts/msyh.ttc")
    args=parser.parse_args()
    info=json.loads(args.prompts.read_text(encoding="utf-8"))["source"]
    frames=info["frame_count"]
    rate=Fraction(info["rate"])
    streams=probe(args.source)
    original=video(streams)
    if int(original["nb_read_frames"])!=frames or Fraction(original["avg_frame_rate"])!=rate:
        raise ValueError("Source frame metadata does not match the prompt file")
    if sha(args.source)!=info["sha256"].lower():
        raise ValueError("Source file hash does not match the prompt file")
    audio=audio_hashes(args.source,streams)
    for index in range(1,frames+1):
        image=args.frames/f"v8_{index:04d}.png"
        if image.stat().st_size<200:
            raise ValueError(f"Invalid render {image}")
    width=768
    height=2*round(width*info["height"]/info["width"]/2)
    args.output.mkdir(parents=True,exist_ok=True)
    command=["ffmpeg","-v","error","-y","-i",str(args.source),"-framerate",str(rate),"-start_number","1",
             "-i",str(args.frames/"v8_%04d.png"),"-filter_complex_threads","4"]
    cols=[]
    labels=("原片","V8 提示词重建")
    for i,label in enumerate(labels):
        base=f"[{i}:v]scale={width}:{height}:flags=lanczos,setsar=1,setpts=N/(({rate})*TB)"
        style=f",pad={width}:{height+38}:0:38:color=0x182135"
        if Path(args.font).is_file():
            style+=f",drawtext=fontfile='{args.font}':text='{label}':fontsize=22:fontcolor=white:x=14:y=6"
        cols.append(base+style+f"[p{i}]")
    cols.append("[p0][p1]hstack=inputs=2:shortest=1[v]")
    reports={}
    for comparison in (True,False):
        name="全片同帧对比.mp4" if comparison else "提示词重建.mp4"
        file=args.output/name
        temp=file.with_suffix(".part.mp4")
        mapping=["-filter_complex",";".join(cols),"-map","[v]"] if comparison else ["-map","1:v"]
        subprocess.run([*command,*mapping,"-map","0:a?","-c:v","libx264","-pix_fmt","yuv420p",
                        "-preset","fast","-crf","18","-c:a","copy","-movflags","+faststart",str(temp)],check=True)
        result=probe(temp)
        media=video(result)
        if (int(media["nb_read_frames"])!=frames or Fraction(media["avg_frame_rate"])!=rate
                or audio_hashes(temp,result)!=audio):
            raise ValueError(f"Output verification failed for {name}")
        temp.replace(file)
        reports[name]={"frames":frames,"fps":str(rate),"width":media["width"],"height":media["height"],
                       "audio_streams":len(audio),"source_audio_sha256_matched":True,"sha256":sha(file)}
    record={"source":info,"prompt_sha256":sha(args.prompts),"videos":reports}
    (args.output/"视频核验.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
