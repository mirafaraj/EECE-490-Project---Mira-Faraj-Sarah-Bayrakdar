# OpenEarthMap mapping and protocol evidence

## Ground-truth values

The official OpenEarthMap project defines eight foreground classes in this order:
bareland, rangeland, developed space, road, tree, water, agriculture land, and
building. The official starter kit loads masks as raw `uint8`, declares nine
classes (`0..8`), and excludes index 0 as background from foreground IoU/F1.
The pinned SatLens notebook uses the same mapping:

| Native ID | Meaning | Headline foreground metric |
|---:|---|---|
| 0 | background / unlabeled land-cover remainder | excluded |
| 1 | bareland | included |
| 2 | rangeland | included |
| 3 | developed space | included |
| 4 | road | included |
| 5 | tree | included |
| 6 | water | included |
| 7 | agriculture land | included |
| 8 | building | included |

All 28 downloaded masks were inspected. Their observed value set is exactly
`{0,1,2,3,4,5,6,7,8}`; no native ignore value occurs. The Hugging Face model
configuration's `semantic_loss_ignore_index=255` is a loss default, not an
OpenEarthMap label observed in this evaluation. Class 0 remains a real model
output and is reported in the all-class metrics, but the headline mIoU and
macro F1 average classes 1–8 to match the checkpoint author's protocol.

## Split caveat

OpenEarthMap v1's distributed ZIP does not include a validation split manifest.
The SatLens training notebook at revision
`b96058915b2e151012b3fbc7ca0bb63a464722d7` constructs 2,687 matched pairs,
sorts the paths, assigns the first 90% to training, and the final 10% (269) to
validation. This is deterministic but not geographically randomized: the 269
tiles come from only eight alphabetically late regions. The 28-tile subset is
therefore described as the **checkpoint-author validation subset**, not as an
independent official leaderboard test set.

## Sources

- Dataset record and archive MD5: https://zenodo.org/records/7223446
- Official class definitions: https://open-earth-map.org/overview_oem.html
- Official region/source licenses: https://open-earth-map.org/attribution.html
- Official starter kit: https://github.com/bao18/open_earth_map
- Pinned SatLens training source: https://github.com/boehnen/satlens/tree/b96058915b2e151012b3fbc7ca0bb63a464722d7

Per-file SHA-256 digests and license attribution are recorded in
`reports/openearthmap_subset_manifest.json`.
