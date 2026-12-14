# Third-party code and methods

| Component | Use here | Source | License |
|---|---|---|---|
| Ultralytics | Modified fork in `Code/ultralytics` | https://github.com/ultralytics/ultralytics | AGPL-3.0 |
| YOLOv9 | Unmodified source in `Code/vendor/yolov9`, GELAN-E backbone and pretrained weights | https://github.com/WongKinYiu/yolov9, commit `5b1ea9a8b3f0ffe4fe0e203ec6232d788bb3fcff` | GPL-3.0 |
| YOLO-World | Text-guided head and generic pretrained weights | https://github.com/AILab-CVC/YOLO-World | See upstream |
| MCR-UOD | Condition-dictionary formulation inherited by SCCR | Cited in the manuscript | See upstream |
| DFA-Det | SDRF (code name `HRAF`) is our implementation of its equations 20-28, not the authors' code; see `Code/README_HRAF.md` | https://doi.org/10.3390/pr14152409 | Paper only |
| VisDrone toolkit | Official evaluation audit, used through a separately pinned checkout | Commit `005445782213e20cb91bc50a597db3dd949e749a` | See upstream |

Datasets (VisDrone, UAVDT, HRSC2016) and pretrained weights are not
redistributed in this repository and remain under their own terms.
