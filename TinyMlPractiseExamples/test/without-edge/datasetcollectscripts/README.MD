py -m pip install -r ml/requirements_collect.txt

py ml/collect_images.py --url http://IP/capture --label mug --count 300
py ml/collect_images.py --url http://IP/capture --label bottle --count 300
py ml/collect_images.py --url http://IP/capture --label unknown --count 300