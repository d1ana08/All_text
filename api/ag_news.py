import torch
import torch.nn as nn
from fastapi import FastAPI, APIRouter
from pydantic import BaseModel
import uvicorn
from torchtext.data import get_tokenizer
from googletrans import Translator
from pathlib import Path


news_app  = APIRouter(prefix='/ag_News', tags=['Ag_news'])

classes = {
  0: 'World',
  1: 'Sports',
  2: 'Business',
  3: 'Sci/Tech'
}


BASE_DIR = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "mysite/models/texts_model.pth"


class CheckNews(nn.Module):
  def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=4):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, x):
    x = self.emb(x)
    _, (h, _) = self.lstm(x)
    x = h[-1]
    x = self.lin(x)
    return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('mysite/models/texts_vocab.pth', weights_only=False)
model = CheckNews(len(vocab)).to(device)
model.load_state_dict(torch.load('mysite/models/texts_model.pth', map_location=device))
model.eval()


tokenizer = get_tokenizer('basic_english')

def change_audio(text):
  return [vocab[i] for i in tokenizer(text)]

class TextSchema(BaseModel):
  word: str

translator = Translator()

@news_app.post('/predict')
async def check_text(text: TextSchema):
  translated_text = (await translator.translate(text.word, dest='en')).text

  num_text = torch.tensor(change_audio(translated_text), dtype=torch.int64).unsqueeze(0).to(device)

  with torch.no_grad():
    pred = model(num_text)
    result = torch.argmax(pred, dim=1).item()
    return {'class': classes[result]}
