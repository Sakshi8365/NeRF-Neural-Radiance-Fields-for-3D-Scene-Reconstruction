param(
    [int]$iters = 50
)

Write-Host "[smoke] creating venv"
python -m venv .venv
.\.venv\Scripts\Activate.ps1

Write-Host "[smoke] installing deps"
pip install -r requirements.txt

Write-Host "[smoke] training quick demo"
python -m src.train --iters $iters --width 32 --height 32 --n-samples 32 --batch-rays 512

Write-Host "[smoke] exporting volume"
python -m src.export_volume --ckpt out/ckpt.pt --res 32 --out viewer/public/volume

Write-Host "[smoke] done. Run a local server in 'viewer' to inspect."