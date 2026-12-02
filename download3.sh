#python3 -u tools/real_matching.py gleif-split \
#    raw/gleif-level1.csv.zip \
#    --output RU=results/real-data/RU-D/right.jsonl \
#    --output US=results/real-data/D/right.jsonl

source ./.venv/bin/activate

python3 tools/real_matching.py eqr \
    2025q3 \
    results/real-data/D/left.jsonl \
    --table contracts