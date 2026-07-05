# SVD Image Compression

A compact, tested implementation of grayscale and RGB image compression using
truncated Singular Value Decomposition. The original empty notebooks have been
replaced by a reproducible Python project with a command-line interface.

## Run

```powershell
python src/svd_compression.py input.ppm output.ppm --rank 20
python -m unittest discover -s tests -v
```

The CLI supports dependency-free binary PGM (`P5`) and PPM (`P6`) images and
reports MSE and PSNR. Lower ranks use fewer components but reduce image quality.
