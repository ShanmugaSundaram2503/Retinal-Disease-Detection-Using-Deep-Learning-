# Retinal Disease Detection on OCT Images
Classifies OCT scans as CNV, DME, DRUSEN or NORMAL. Educational prototype only.

## Run
    pip install -r requirements.txt
    python src/numpy_nn.py
    python src/train.py --data data/OCT2017 --model resnet18
    python src/evaluate.py --data data/OCT2017
    streamlit run app.py
    python make_slides.py

Data layout: `data/OCT2017/{train,test}/{CNV,DME,DRUSEN,NORMAL}/*.jpeg`
Models: custom, resnet18, vgg16, mobilenet_v2, densenet121
