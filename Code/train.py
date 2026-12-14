import argparse
from pathlib import Path
import torch
from ultralytics import YOLOWorld

# Avoid deterministic constraint errors with certain CUDA operations
torch.use_deterministic_algorithms(False)

def parse_args():
    parser = argparse.ArgumentParser(description="Train CausalUAV (Evidential Causal YOLO-World) on UAV Datasets")
    parser.add_argument("--model", type=str, default="ultralytics/cfg/models/v8/yolov8s-worldv2.yaml",
                        help="Model configuration YAML or pretrained weights")
    parser.add_argument("--weights", type=str, default="yolov8s-worldv2.pt",
                        help="Initial pretrained weights to load (optional)")
    parser.add_argument("--data", type=str, default="ultralytics/data/VisDrone.yaml",
                        help="Dataset configuration YAML path")
    parser.add_argument("--epochs", type=int, default=75,
                        help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Image size for training (e.g., 1280, 1536)")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--device", type=str, default="0",
                        help="Device identifier (e.g., '0', '0,1', or 'cpu')")
    parser.add_argument("--name", type=str, default="causal_uav_exp",
                        help="Experiment name under runs/detect")
    parser.add_argument("--confounder", type=str, default="confounder.txt",
                        help="Path to confounder descriptions text file")
    return parser.parse_args()

def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    # Resolve paths
    model_cfg = args.model if Path(args.model).is_absolute() else str(project_root / args.model)
    data_cfg = args.data if Path(args.data).is_absolute() else str(project_root / args.data)
    confounder_file = args.confounder if Path(args.confounder).is_absolute() else str(project_root / args.confounder)

    print("=" * 60)
    print("🚀 Initializing CausalUAV Training...")
    print(f"• Model Config: {model_cfg}")
    print(f"• Dataset Config: {data_cfg}")
    print(f"• Confounder File: {confounder_file}")
    print(f"• Epochs: {args.epochs} | Batch: {args.batch} | ImgSz: {args.imgsz}")
    print(f"• Device: {args.device}")
    print("=" * 60)

    # Initialize YOLOWorld with Evidential Causal components
    model = YOLOWorld(model_cfg)

    # Load pretrained weights if provided and exists
    if args.weights and Path(args.weights).exists():
        print(f"Loading pretrained weights from {args.weights}...")
        model.load(args.weights)

    # Start training
    train_results = model.train(
        data=data_cfg,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/detect",
        name=args.name
    )

    print("✅ Training finished successfully!")
    return train_results

if __name__ == "__main__":
    main()
