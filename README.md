<p align="center"><img src=".github/banner.svg" width="100%" alt="AI/ML Playground: Learn by changing things" /></p>

# AI/ML Playground

A Streamlit app for teaching machine learning live. Each page is a demo you can change in front of a class, from logistic regression to depth maps.

| Page | What you can try |
| --- | --- |
| Logistic regression | Generate data, change regularization, watch the decision boundary move |
| Embeddings | Plot words in 2D and 3D and compare their similarity |
| Depth estimation | Turn a photo into a depth map with MiDaS |
| YOLO | Detect objects in an image |
| Gaussian splatting | Explore a synthetic splat scene |
| Neuroevolution | See how a network learns to play Mario |
| OpenRouter | Chat with hosted language models |
| Tools | Short tours of Cursor, AI agents, Hugging Face, Kaggle and Colab |

## Run it

```bash
git clone https://github.com/couder-04/ai-ml-playground.git
cd ai-ml-playground
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run ml_showcase.py
```

The first YOLO or MiDaS run downloads about 90 MB of model weights.

To use the OpenRouter page, copy `.env.example` to `.env` and add your `OPENROUTER_API_KEY`. The app skips optional packages that are missing.

The app is all in `ml_showcase.py`. The other notebooks and images are scratch work and article drafts.
