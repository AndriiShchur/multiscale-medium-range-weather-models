# Data preparation

Install `requirements-data.txt` alongside the model environment. To regenerate the mesh,
install JIGSAW and `jigsawpy` and configure `JIGSAW_BIN` in notebook 01.

1. Set up local CDS credentials. Run `python scripts/data/download_era5.py --config configs/data/era5_global_1deg.yaml` and repeat for the required regional recipes (`025deg` and `01deg`). See [raw](raw/README.md).
2. To rebuild graph assets, supply [elevation](dem/README.md) and [water features](natural_earth/README.md), then run notebooks 01–06 for the chosen region. These assets are already supplied in [graph](graph/README.md) and [stats](stats/README.md).
3. Run notebook 07 or `python scripts/data/build_g1_g2_shards.py --config configs/data/g1_g2_shards.yaml`. For Ukraine use `g1_g2_shards_ukr.yaml`. See [UK shards](shards_g1_g2/README.md) and [Ukraine shards](shards_g1_g2_ukr/README.md).

UK data and training recipes use the unsuffixed filenames. Ukraine uses `_ukr`. Graph and evaluation recipes use explicit `_uk` and `_ukr` suffixes.
