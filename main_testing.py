import os
import torch
from evaluation import evaluation

if __name__ == "__main__":
    # *** CONFIGURATION SECTION ***
    
    # Test size: Number of images to test on (None = full dataset)
    # Your dataset: 1 image = 1 caption (5000 images, 5000 captions total)
    # Examples:
    #   test_size=100  -> 100 images, 100 captions (~1-2 min on CPU)
    #   test_size=500  -> 500 images, 500 captions (~5-10 min on CPU)
    #   test_size=1000 -> 1000 images, 1000 captions (~10-20 min on CPU)
    #   test_size=None -> Full dataset: 5000 images, 5000 captions (~50-100 min on CPU)
    test_size = 1000  # *** CHANGE THIS VALUE TO TEST ON MORE/LESS DATA ***
    
    # GPU/CPU: Automatically use GPU if available, otherwise CPU
    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        print("GPU detected - will use GPU for faster testing")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ''
        print("No GPU detected - will use CPU (slower)")
    
    # Paths configuration
    data_path = './data'
    vocab_path = './vocab'
    model_path_SAF = './pretrained_models/f30k_n02_SAF_model_best.pth.tar'
    model_path_SGR = './pretrained_models/f30k_n02_SGR_model_best.pth.tar'
    
    print("="*60)
    print("Testing L2RM Models on Flickr30K")
    print("="*60)
    print(f"SAF Model: {model_path_SAF}")
    print(f"SGR Model: {model_path_SGR}")
    print(f"Data Path: {data_path}")
    print(f"Vocab Path: {vocab_path}")
    if test_size:
        print(f"Test Size: {test_size} images ({test_size} captions)")
    else:
        print(f"Test Size: Full dataset (5000 images, 5000 captions)")
    print("="*60)
    
    # Run evaluation with both models (ensemble)
    evaluation(
        model_path=[model_path_SAF, model_path_SGR],
        data_path=data_path,
        vocab_path=vocab_path,
        split='test',
        fold5=False,
        test_size=test_size  # *** Pass test_size parameter ***
    )