"""Fine-tune RF-DETR on a football dataset (COCO format: DATASET/{train,valid,test}/_annotations.coco.json).

Usage: python -m gegen.train_ball DATASET --out models/football --epochs 15 --resolution 896 [--init CHECKPOINT]
The resulting checkpoint is used with: python -m gegen.run VIDEO --weights models/football/checkpoint_best_total.pth
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default="models/football")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--resolution", type=int, default=896)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--init", default=None, help="start from this checkpoint (e.g. the current detector) instead of COCO weights")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (lower when continuing from a fine-tuned checkpoint)")
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    model = RFDETRMedium(resolution=a.resolution, **({'pretrain_weights': a.init} if a.init else {}))
    model.train(dataset_dir=a.dataset, epochs=a.epochs, batch_size=a.batch, grad_accum_steps=8 // a.batch,
                **({'lr': a.lr} if a.lr else {}),
                output_dir=a.out, early_stopping=True, early_stopping_patience=4, num_workers=2)


if __name__ == "__main__":
    main()
