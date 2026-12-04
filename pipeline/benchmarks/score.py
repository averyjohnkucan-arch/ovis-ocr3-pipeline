"""Score a complete set of Markdown predictions with the pinned OmniDocBench evaluator."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


EVALUATOR = "7ddb8df411ad9bd2fff139acafe0ed16aa1694fe"
IMAGE = "ghcr.io/zeng-weijun/omnidocbench-eval@sha256:6116ad72172e763b5c43e963d5efebf2093f2362b975f58156ce4f6c9142e617"
PYTHON = "/opt/miniconda310/envs/omnidocbench_v16_smoke_20260408_py310/bin/python"
PATH = "/usr/local/texlive/2025/bin/x86_64-linux:" + str(Path(PYTHON).parent) + ":/usr/local/bin:/usr/bin:/bin"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ground_truth", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--evaluator", required=True, type=Path, help="clean checkout of the official OmniDocBench repository")
    p.add_argument("--rootfs", type=Path, help="unpacked official image root for bubblewrap, default uses Docker")
    p.add_argument("--workers", type=int, default=8, choices=range(1, 65), metavar="1–64")
    args = p.parse_args()
    gt, pred, out, repo = (v.expanduser().resolve() for v in (args.ground_truth, args.predictions, args.output, args.evaluator))
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if head != EVALUATOR or subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD"]).returncode:
        p.error(f"The official evaluator must match commit {EVALUATOR}.")
    rows = json.loads(gt.read_bytes())
    names = [Path(row["page_info"]["image_path"]).stem + ".md" for row in rows]
    missing = [name for name in names if not (pred / name).is_file()]
    if missing:
        p.error(f"{len(missing)} of {len(rows)} predictions are missing, including {missing[0]}.")
    out.mkdir(parents=True, exist_ok=False)
    logs = out / "logs"
    logs.mkdir()
    config = {"end2end_eval": {"dataset": {"dataset_name": "end2end_dataset", "ground_truth":
              {"data_path": "/mnt/ground-truth.json"}, "prediction": {"data_path": "/mnt/predictions"},
              "match_method": "quick_match", "match_workers": args.workers, "quick_match_truncated_timeout_sec": 300,
              "match_timeout_sec": 420, "timeout_fallback_max_chunk_span": 10, "timeout_fallback_order_penalty": .10},
              "metrics": {"text_block": {"metric": ["Edit_dist"]}, "display_formula":
              {"metric": ["Edit_dist", "CDM"], "cdm_workers": args.workers},
              "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": args.workers}, "reading_order": {"metric": ["Edit_dist"]}}}}
    (out / "evaluation.yaml").write_text(json.dumps(config, indent=2) + "\n")
    env = {"PATH": PATH, "HOME": "/tmp", "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/workspace",
           "CDM_CJK_FONT": "gkai", "CONDA_PREFIX": str(Path(PYTHON).parent.parent),
           "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "HF_HOME": "/tmp/hf", "XDG_CACHE_HOME": "/tmp/cache", "HF_HUB_OFFLINE": "1"}
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".omni-code-") as temporary:
        stage = Path(temporary)
        # Only the official source is executed. Precreate the mount points so the
        # code tree can be read-only inside both container implementations.
        for name in ("src", "metrics", "tools"):
            shutil.copytree(repo / name, stage / name)
        shutil.copy2(repo / "pdf_validation.py", stage / "pdf_validation.py")
        (stage / "logs").mkdir()
        (stage / "result").mkdir()
        # ImageMagick passes a temporary path to Ghostscript. Keep the
        # evaluator's relative CDM inputs under the same private temporary
        # working directory. Otherwise a valid formula can silently score zero.
        mounts = [(stage, "/workspace", True), (gt, "/mnt/ground-truth.json", True),
                  (pred, "/mnt/predictions", True), (out, "/tmp/result", False), (logs, "/tmp/logs", False)]
        if args.rootfs:
            cmd = ["bwrap", "--die-with-parent", "--unshare-net", "--ro-bind", str(args.rootfs.resolve()), "/",
                   "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/mnt", "--clearenv"]
            for k, v in env.items():
                cmd.extend(["--setenv", k, v])
            for src, target, readonly in mounts:
                cmd.extend(["--ro-bind" if readonly else "--bind", str(src), target])
            cmd.extend(["--chdir", "/tmp", PYTHON])
        else:
            cmd = ["docker", "run", "--rm", "--read-only", "--network=none", "--tmpfs", "/tmp:rw,exec",
                   "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", "/tmp", "--entrypoint", PYTHON]
            for k, v in env.items():
                cmd.extend(["--env", f"{k}={v}"])
            for src, target, readonly in mounts:
                cmd.extend(["--volume", str(src) + ":" + target + (":ro" if readonly else ":rw")])
            cmd.append(IMAGE)
        controls = (
            "import json\n"
            "from src.metrics.cdm_metric import CDM\n"
            "m = CDM('result/render-controls')\n"
            "pairs = [('identical','E=mc^2','E=mc^2'),('different','a+b','x-y'),"
            "('cjk','效率+1','效率+1'),('malformed','x+y',r'\\notAnOCRCommand{{')]\n"
            "v = {k:m.evaluate(a,b,k)['F1_score'] for k,a,b in pairs}\n"
            "print(json.dumps(v, ensure_ascii=False))\n"
            "assert v['identical'] >= .99 and v['cjk'] >= .9 and v['different'] < 1 and v['malformed'] < 1\n"
        )
        with (out / "render-controls.log").open("w") as log:
            subprocess.run([*cmd, "-c", controls], check=True, stdout=log, stderr=subprocess.STDOUT)
        cmd.extend(["/workspace/pdf_validation.py", "--config", "/tmp/result/evaluation.yaml"])
        with (out / "evaluation.log").open("w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    metrics = out / "predictions_quick_match_run_summary.json"
    if not metrics.is_file():
        raise RuntimeError(f"The official evaluator did not produce its run summary. See {out / 'evaluation.log'}")
    with (out / "evaluation.log").open(errors="replace") as log:
        if any("Last OS error: Permission denied" in line for line in log):
            raise RuntimeError(f"Formula rendering encountered a filesystem permission error. See {out / 'evaluation.log'}")
    # This is the evaluator's leaderboard summary. It averages table and
    # formula scores within each page before averaging across pages.
    leaderboard = json.loads(metrics.read_bytes())["notebook_metric_summary"]
    print(json.dumps(leaderboard, ensure_ascii=False, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
