mkdir -p raw

curl -fL --retry 3 \
  https://goldencopy.gleif.org/api/v2/golden-copies/publishes/lei2/latest.csv \
  -o raw/gleif-level1.csv.zip

unzip -t raw/gleif-level1.csv.zip
