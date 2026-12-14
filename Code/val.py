import argparse
from pathlib import Path
from ultralytics import YOLOWorld

def parse_args():
    parser = argparse.ArgumentParser(description="Validate CausalUAV model on UAV benchmark")
    parser.add_argument("--weights", type=str, default="runs/detect/causal_uav_exp/weights/best.pt",
                        help="Path to trained model weights (.pt)")
    parser.add_argument("--data", type=str, default="ultralytics/data/VisDrone.yaml",
                        help="Path to dataset YAML")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Inference image size")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA device id or 'cpu'")
    parser.add_argument("--conf", type=float, default=0.20,
                        help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50,
                        help="NMS IoU threshold")
    return parser.parse_args()

def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    weights_path = args.weights if Path(args.weights).is_absolute() else str(project_root / args.weights)
    data_path = args.data if Path(args.data).is_absolute() else str(project_root / args.data)

    print("=" * 60)
    print("📊 Evaluating CausalUAV...")
    print(f"• Weights: {weights_path}")
    print(f"• Data: {data_path}")
    print(f"• ImgSz: {args.imgsz} | Batch: {args.batch} | Conf: {args.conf}")
    print("=" * 60)

    model = YOLOWorld(weights_path)
    metrics = model.val(
        data=data_path,
        device=args.device,
        batch=args.batch,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou
    )

    print("\n" + "=" * 60)
    print(f"🎯 Overall mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"🎯 Overall mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"🎯 Overall mAP@0.75     : {metrics.box.map75:.4f}")
    print("-" * 60)
    print("Category Breakdown (mAP@0.5:0.95):")
    for idx, (cls_name, ap) in enumerate(zip(metrics.names.values(), metrics.box.maps)):
        print(f"  [{idx:02d}] {cls_name:<16}: {ap:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
