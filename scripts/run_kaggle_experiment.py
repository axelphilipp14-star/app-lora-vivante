"""
Lanceur CLI propre pour les runs Kaggle T4 de mesure (Points 1 et 3) :
- Notebook privé, T4 fp16, -t 900, zéro tunnel
- Suivi via `kaggle kernels logs <owner>/<slug>/<version> --follow`
- Enregistre run_meta.json (incluant seed), telemetry.jsonl, eval_comparison.json et adapter/
  dans un nouveau dossier outputs/<run_name>/.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle_kernel"))
sys.path.insert(0, str(ROOT / "studio"))

import build_persona_kernel  # noqa: E402
import live_trainer  # noqa: E402


def run_one(
    *,
    dataset: str,
    run_name: str,
    slug: str,
    title: str,
    num_steps: int,
    learning_rate: float,
    lora_r: int,
    seed: int,
    target_mode: str = "all",
    model_id: str = "Qwen/Qwen3-1.7B",
    est_gpu_h: str = "~0,07 h",
) -> Path:
    ds_path = ROOT / "data" / f"{dataset}.json"
    if not ds_path.is_file():
        raise FileNotFoundError(ds_path)

    out_dir = ROOT / "outputs" / run_name
    if out_dir.exists():
        raise FileExistsError(f"Refus d'écraser un dossier existant : {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    username = live_trainer.load_saved_username() or "axelphilippe"
    kdir = ROOT / f"kaggle_kernel_{re.sub(r'[^a-z0-9_]+', '_', run_name.lower())}"

    print(
        f"\n[run] Lancement Kaggle privé : {run_name} | dataset={dataset} | "
        f"lr={learning_rate} steps={num_steps} r={lora_r} seed={seed} | coût estimé {est_gpu_h} GPU",
        flush=True,
    )
    build_persona_kernel.build(
        dataset_path=ds_path,
        out_dir=kdir,
        username=username,
        title=title,
        slug=slug,
        num_steps=num_steps,
        learning_rate=learning_rate,
        lora_r=lora_r,
        target_mode=target_mode,
        model_id=model_id,
        seed=seed,
    )

    kaggle_bin = live_trainer.resolve_kaggle_bin()
    push = subprocess.run(
        [kaggle_bin, "kernels", "push", "-p", str(kdir), "-t", "900", "--accelerator", "NvidiaTeslaT4"],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (push.stdout + "\n" + push.stderr).strip()
    print(combined, flush=True)
    if push.returncode != 0:
        raise RuntimeError(f"kaggle push failed: {combined}")

    kernel_id = f"{username}/{slug}"
    m_url = re.search(r"kaggle\.com/code/([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)", combined)
    if m_url:
        kernel_id = m_url.group(1)
    m_ver = re.search(r"version\s+(\d+)", combined, flags=re.IGNORECASE)
    version = m_ver.group(1) if m_ver else None

    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "backend": "kaggle",
                "model_id": model_id,
                "dataset_id": dataset,
                "seed": int(seed),
                "kernel_id": kernel_id,
                "kaggle_url": f"https://www.kaggle.com/code/{kernel_id}",
                "version": version,
                "preset": {
                    "num_steps": int(num_steps),
                    "learning_rate": float(learning_rate),
                    "lora_r": int(lora_r),
                    "target_mode": target_mode,
                    "seed": int(seed),
                },
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Attendre RUNNING / COMPLETE puis suivre logs --follow
    followed = False
    for _ in range(120):
        st = subprocess.run([kaggle_bin, "kernels", "status", kernel_id], capture_output=True, text=True)
        txt = (st.stdout + " " + st.stderr).strip()
        if "RUNNING" in txt and not followed:
            followed = True
            if version:
                subprocess.run(
                    [kaggle_bin, "kernels", "logs", f"{kernel_id}/{version}", "--follow"],
                    check=False,
                )
        if "COMPLETE" in txt:
            break
        if "ERROR" in txt or "CANCEL" in txt:
            raise RuntimeError(f"Kernel error ({run_name}): {txt}")
        time.sleep(3)

    # Attendre que COMPLETE soit stable avant output
    for _ in range(60):
        st = subprocess.run([kaggle_bin, "kernels", "status", kernel_id], capture_output=True, text=True)
        txt = (st.stdout + " " + st.stderr).strip()
        if "COMPLETE" in txt:
            break
        if "ERROR" in txt or "CANCEL" in txt:
            raise RuntimeError(f"Kernel error ({run_name}): {txt}")
        time.sleep(3)

    subprocess.run([kaggle_bin, "kernels", "output", kernel_id, "-p", str(out_dir)], check=True)
    print(f"[run] Téléchargé dans {out_dir}", flush=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--est-gpu", default="~0,07 h")
    args = ap.parse_args()
    run_one(
        dataset=args.dataset,
        run_name=args.run_name,
        slug=args.slug,
        title=args.title,
        num_steps=args.steps,
        learning_rate=args.lr,
        lora_r=args.r,
        seed=args.seed,
        est_gpu_h=args.est_gpu,
    )


if __name__ == "__main__":
    main()
