"""Assemble source, archive reference and two independently rendered camera views."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def probe(path):
    params = ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
              "-show_entries", "stream=nb_read_frames,width,height,avg_frame_rate", "-of", "json", str(path)]
    return json.loads(subprocess.check_output(params))["streams"][0]


def audio_sha(path):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                                    "-c", "copy", "-f", "hash", "-hash", "sha256", "-"],
                                   text=True).strip()


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    source, reference = probe(args.source), probe(args.reference)
    count = int(source["nb_read_frames"])
    fps = source["avg_frame_rate"]
    assert int(reference["nb_read_frames"]) >= args.start+count
    assert source["avg_frame_rate"] == reference["avg_frame_rate"]
    for i in range(1,count+1):
        for v in ("original","right"):
            path = args.frames / f"frame_{i:04d}_{v}.png"
            with path.open("rb") as image:
                assert path.stat().st_size > 100 and image.read(8)==b"\x89PNG\r\n\x1a\n", path
    width=480
    height=round(width*source["height"]/source["width"]/2)*2
    font="/mnt/c/Windows/Fonts/msyh.ttc"
    titles=("原片", "包内白模参考", args.title+" · 原运镜", args.title+" · 右移观察")
    parts=[]
    for i,title in enumerate(titles):
        limited=f"trim=start_frame={args.start}:end_frame={args.start+count}," if i==1 else ""
        parts.append(f"[{i}:v]{limited}scale={width}:{height}:flags=lanczos,setsar=1,"
                     f"setpts=N/(({fps})*TB),pad=iw:ih+32:0:32:color=0x171e27,"
                     f"drawtext=fontfile='{font}':text='{title}':fontsize=17:fontcolor=white:x=11:y=6[p{i}]")
    parts.append("[p0][p1][p2][p3]hstack=inputs=4:shortest=1[v]")
    tmp=args.output.with_name(args.output.stem+".part.mp4")
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(args.source),"-i",str(args.reference),
                    "-framerate",fps,"-start_number","1","-i",str(args.frames/"frame_%04d_original.png"),
                    "-framerate",fps,"-start_number","1","-i",str(args.frames/"frame_%04d_right.png"),
                    "-filter_complex_threads","3","-filter_complex",";".join(parts),"-map","[v]","-map","0:a:0",
                    "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
                    "-c:a","copy","-movflags","+faststart",str(tmp)],check=True)
    final=probe(tmp)
    assert int(final["nb_read_frames"])==count and final["width"]==width*4
    assert audio_sha(args.source)==audio_sha(tmp)
    tmp.replace(args.output)
    audit={"frames":count,"source_start_frame0":args.start,"fps":fps,"width":final["width"],
           "height":final["height"],"clip_audio_packets_identical":True,
           "sha256":digest(args.output),"clip_sha256":digest(args.source),
           "archive_reference_sha256":digest(args.reference),"label":args.title}
    args.output.with_suffix(".json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print(args.output.name,count,"frames",flush=True)


if __name__ == "__main__":
    main()
