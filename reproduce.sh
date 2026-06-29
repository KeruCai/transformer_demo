#!/bin/bash
#!/bin/bash
set -e

echo "========================================"
echo "Modern Transformer Reproduction Script"
echo "========================================"

echo ""
echo "[1/4] Running unit tests..."
python -u -m pytest tests/ -v

echo ""
echo "[2/4] Training model..."

python -u train.py \
    --config configs/tiny_config.yaml \
    --steps 500 \
    --batch_size 4 \
    --lr 3e-4 \
    --optimizer adamw

echo ""
echo "[3/4] Running validation..."

python -u validate.py \
    --config configs/tiny_config.yaml \
    --checkpoint checkpoints/final.pt

echo ""
echo "[4/4] Generating sample text..."

python -u generate.py \
    --config configs/tiny_config.yaml \
    --checkpoint checkpoints/final.pt \
    --prompt "Once upon a time" \
    --max_new_tokens 100 \
    --temperature 0.7 \
    --top_k 30

echo ""
echo "========================================"
echo "Reproduction Complete"
echo "========================================"