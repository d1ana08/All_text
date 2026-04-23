import torch
import torch.nn as nn
from fastapi import APIRouter
from pydantic import BaseModel
from torchtext.data import get_tokenizer
from googletrans import Translator
from pathlib import Path

emotion_app = APIRouter(prefix='/emotion', tags=['Goemotions'])

BASE_DIR = Path(__file__).resolve().parent.parent

class Emotion(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.lin = nn.Linear(128, 28)

    def forward(self, x):
        x = self.emb(x)
        _, (h, _) = self.lstm(x)
        x = h[-1]
        x = self.lin(x)
        return x

names = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring',
    'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude',
    'grief', 'joy', 'love', 'nervousness', 'optimism', 'pride',
    'realization', 'relief', 'remorse', 'sadness', 'surprise', 'neutral'
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('mysite/models/emotion_vocab.pth', weights_only=False)
model = Emotion(len(vocab)).to(device)
model.load_state_dict(torch.load('mysite/models/emotion_model.pth', map_location=device))
model.eval()

tokenizer = get_tokenizer('basic_english')

def change_audio(text):
    return [vocab[i] for i in tokenizer(text)]

class TextSchema(BaseModel):
    word: str

translator = Translator()

@emotion_app.post('/predict')
async def check_text(text: TextSchema):
    translated_text = (await translator.translate(text.word, dest='en')).text
    num_text = torch.tensor(change_audio(translated_text), dtype=torch.int64).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(num_text)
        probs = torch.sigmoid(pred)[0]
        predicted_labels = [names[i] for i, p in enumerate(probs) if p.item() > 0.5]

        if not predicted_labels:
            best_idx = torch.argmax(probs).item()
            predicted_labels = [names[best_idx]]

    return {
        'translated_text': translated_text,
        'emotions': predicted_labels
    }