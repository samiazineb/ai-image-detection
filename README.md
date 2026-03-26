# 🤖 AI Image Detection

> Détection automatique des images générées par intelligence artificielle à l'aide de réseaux de neurones convolutifs (CNN).

---

## 📌 Description

Ce projet propose une API permettant de classifier une image comme **réelle** ou **générée par IA**. Il utilise un modèle CNN (basé sur des architectures comme ResNet ou VGG) entraîné pour distinguer les images authentiques des images synthétiques.

---

## 🚀 Fonctionnalités

- Détection d'images générées par IA (GAN, Diffusion, etc.)
- API REST pour l'intégration dans d'autres projets
- Basé sur un modèle CNN performant (ResNet / VGG)
- Résultat rapide avec score de confiance

---

## 🛠️ Technologies utilisées

- **Python 3.x**
- **TensorFlow / PyTorch** (selon ton choix)
- **Flask / FastAPI** (pour l'API)
- **CNN** : ResNet, VGG ou architecture personnalisée

---

## 📦 Installation

```bash
# Cloner le dépôt
git clone https://github.com/TON_USERNAME/ai-image-detection.git
cd ai-image-detection

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Windows : venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

---

## ▶️ Lancer l'API

```bash
python app.py
```

L'API sera disponible sur : `http://localhost:5000`

---

## 📡 Utilisation de l'API

### Endpoint : `POST /predict`

**Requête :**
```bash
curl -X POST http://localhost:5000/predict \
  -F "image=@chemin/vers/image.jpg"
```

**Réponse :**
```json
{
  "prediction": "AI Generated",
  "confidence": 0.97
}
```

---

## 📁 Structure du projet

```
ai-image-detection/
│
├── app.py                  # Point d'entrée de l'API
├── model/
│   └── model.py            # Définition du modèle CNN
├── utils/
│   └── preprocess.py       # Prétraitement des images
├── requirements.txt
└── README.md
```

---

## 📊 Performances du modèle

| Métrique   | Score  |
|------------|--------|
| Accuracy   | ~XX%   |
| Precision  | ~XX%   |
| Recall     | ~XX%   |

> *(Remplace les XX par tes résultats réels)*

---

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésite pas à ouvrir une **issue** ou une **pull request**.

---

## 📄 Licence

Ce projet est sous licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus de détails.
