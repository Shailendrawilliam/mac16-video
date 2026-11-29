"""mac16-batch: render a list of jobs one after another (overnight), with a JSON report.

  mac16-batch jobs.json                    # report -> batch_report.json next to jobs.json
  mac16-batch jobs.json --resume           # skip jobs whose output already exists
  mac16-batch jobs.json --no-cool          # full speed (default is --cool for thermal safety)

jobs.json: [{"image": "scene.jpg", "prompt": "...", "output": "out/shot1.mp4", "flags": ["--preset", "turbo720"]}, ...]
  image is optional (text-to-video); flags is a list or a string ("--preset turbo720 --auto-qa").
  Relative image/output paths are relative to jobs.json.

The whole batch runs under `caffeinate -dims` (no display/idle/disk/system sleep). Jobs run sequentially in
separate processes (one at a time on 16 GB); a failed job is recorded and the batch goes on. The report is
rewritten after every job, so it is readable while the batch runs and survives a crash.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # model dirs in presets are relative to the repo root
MAC16 = Path(sys.executable).with_name("mac16")


def load_jobs(path):
    jobs = json.loads(Path(path).read_text())
    if not isinstance(jobs, list) or not jobs:
        raise SystemExit("[mac16-batch] jobs.json must be a non-empty array")
    base = Path(path).resolve().parent
    out = []
    for i, j in enumerate(jobs, 1):
        if not isinstance(j, dict) or not str(j.get("prompt", "")).strip() or not j.get("output"):
            raise SystemExit(f"[mac16-batch] job {i}: needs prompt and output")
        flags = j.get("flags") or []
        flags = shlex.split(flags) if isinstance(flags, str) else [str(f) for f in flags]
        if "--output-path" in flags or "--image" in flags:
            raise SystemExit(f"[mac16-batch] job {i}: put image/output in their own fields, not in flags")
        image = (base / j["image"]).resolve() if j.get("image") else None
        if image and not image.exists():
            raise SystemExit(f"[mac16-batch] job {i}: image not found: {image}")
        out.append({"n": i, "prompt": j["prompt"], "image": str(image) if image else None,
                    "output": str((base / j["output"]).resolve()), "flags": flags})
    return out


def qa_summary(output):
    """Scores from <output>.qa.json (written by --auto-qa), or None."""
    p = Path(f"{output}.qa.json")
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    best = next((a for a in r.get("attempts", []) if a.get("seed") == r.get("seed")), {})
    return {"passed": r.get("passed"), "seed": r.get("seed"), "attempts": len(r.get("attempts", [])),
            "median": best.get("median"), "min": best.get("min"),
            "bad_frames": best.get("bad_frames"), "frames": best.get("frames")}


def run_job(job, cool):
    cmd = [str(MAC16), job["prompt"], "--output-path", job["output"], *job["flags"]]
    if job["image"]:
        cmd += ["--image", job["image"]]
    if cool and "--cool" not in cmd:
        cmd.append("--cool")
    Path(job["output"]).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{job['output']}.qa.json").unlink(missing_ok=True)  # no stale QA scores from an earlier run
    log = Path(f"{job['output']}.log")
    t = time.time()
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    secs = time.time() - t
    ok = rc == 0 and Path(job["output"]).exists()
    tail = [] if ok else log.read_text(errors="replace").strip().splitlines()[-5:]
    return {"status": "pass" if ok else "fail", "exit_code": rc, "seconds": round(secs, 1),
            "cooled": "--cool" in cmd, "log": str(log), **({"error_tail": tail} if tail else {})}


def main():
    ap = argparse.ArgumentParser(description="Render mac16 jobs sequentially (overnight) with a JSON report")
    ap.add_argument("jobs", help="jobs.json: [{image, prompt, output, flags}]")
    ap.add_argument("--report", help="report path (default: batch_report.json next to jobs.json)")
    ap.add_argument("--no-cool", action="store_true", help="do not add --cool (default adds it: thermal safety)")
    ap.add_argument("--resume", action="store_true", help="skip jobs whose output already exists")
    a = ap.parse_args()
    if not MAC16.exists():
        raise SystemExit(f"[mac16-batch] {MAC16} not found (install mac16-video into this venv)")
    jobs = load_jobs(a.jobs)
    report_path = Path(a.report or Path(a.jobs).resolve().with_name("batch_report.json"))
    # caffeinate -w exits with this process; -dims: no display, idle, disk or system sleep.
    caf = subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
    report = {"jobs_file": str(Path(a.jobs).resolve()), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "cool": not a.no_cool, "caffeinate": True, "results": []}

    def write():
        r = report["results"]
        report["summary"] = {"total": len(jobs), "done": len(r), "pass": sum(x["status"] == "pass" for x in r),
                             "fail": sum(x["status"] == "fail" for x in r),
                             "skipped": sum(x["status"] == "skipped" for x in r),
                             "render_seconds": round(sum(x.get("seconds", 0) for x in r), 1)}
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        tmp.replace(report_path)

    try:
        for job in jobs:
            entry = {"n": job["n"], "output": job["output"], "image": job["image"], "flags": job["flags"]}
            if a.resume and Path(job["output"]).exists():
                entry.update(status="skipped", qa=qa_summary(job["output"]))
            else:
                print(f"[mac16-batch] job {job['n']}/{len(jobs)} -> {job['output']}", flush=True)
                entry.update(run_job(job, not a.no_cool))
                entry["qa"] = qa_summary(job["output"]) if entry["status"] == "pass" else None
                q = entry["qa"]
                print(f"[mac16-batch] job {job['n']}: {entry['status'].upper()} in {entry['seconds']} s"
                      + (f", QA {'pass' if q['passed'] else 'fail'} median {q['median']}" if q else ""), flush=True)
            report["results"].append(entry)
            write()
    finally:
        report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write()
        caf.terminate()
    s = report["summary"]
    print(f"[mac16-batch] {s['pass']} pass, {s['fail']} fail, {s['skipped']} skipped, "
          f"{s['render_seconds'] / 60:.1f} min rendering -> {report_path}")
    sys.exit(1 if s["fail"] else 0)


if __name__ == "__main__":
    main()
