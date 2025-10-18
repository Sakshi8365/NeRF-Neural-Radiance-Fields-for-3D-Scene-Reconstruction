param(
    [Parameter(Mandatory = $true)][string]$Video,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [int]$Fps = 2,
    [string]$ColmapExe = "colmap"
)

# 1) Extract frames using ffmpeg
Write-Host "[prep] Extracting frames at $Fps fps"
$images = Join-Path $OutDir "images"
New-Item -ItemType Directory -Force -Path $images | Out-Null
ffmpeg -i $Video -vf fps=$Fps "$images\frame_%05d.png"

# 2) Run COLMAP (sparse reconstruction)
Write-Host "[prep] Running COLMAP"
$db = Join-Path $OutDir "database.db"
$colmapImgs = $images
$colmapSparse = Join-Path $OutDir "sparse"
New-Item -ItemType Directory -Force -Path $colmapSparse | Out-Null

# Feature extraction
& $ColmapExe feature_extractor --database_path $db --image_path $colmapImgs | Write-Host
# Exhaustive matcher (ok for small scenes)
& $ColmapExe exhaustive_matcher --database_path $db | Write-Host
# Mapper
$workspace = Join-Path $OutDir "workspace"
New-Item -ItemType Directory -Force -Path $workspace | Out-Null
& $ColmapExe mapper --database_path $db --image_path $colmapImgs --output_path $colmapSparse | Write-Host

# 3) Convert COLMAP model to text (model_converter)
Write-Host "[prep] Converting COLMAP model to TXT"
$txtModel = Join-Path $OutDir "sparse_txt"
New-Item -ItemType Directory -Force -Path $txtModel | Out-Null
& $ColmapExe model_converter --input_path $colmapSparse/0 --output_path $txtModel --output_type TXT | Write-Host

# 4) Build transforms.json
Write-Host "[prep] Building transforms.json"
$transforms = Join-Path $OutDir "transforms_train.json"
python -m src.tools.colmap_to_transforms --sparse $txtModel --images $images --out $transforms

Write-Host "[prep] Done. Dataset ready at $OutDir"
