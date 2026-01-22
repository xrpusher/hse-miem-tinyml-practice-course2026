py -m pip install -r ml/requirements_train.txt
py ml/train_and_convert.py --data data/processed_96_gray --out artifacts --epochs 25
