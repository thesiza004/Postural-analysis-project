Projet_sst - Analyse Posturale RULA


Pré-requis
----------
- Python 3.8+ installé
- Microsoft Visual C++ Build Tools (sur Windows, utile si l'installation de certaines roues échoue)

Installation (recommandée dans un environnement virtuel)
----------------------------------------------------
1. Créez et activez un environnement virtuel:

	# Bash 
	python -m venv venv
	source venv/bin/activate

	# Windows PowerShell
	python -m venv venv
	.\\venv\\Scripts\\Activate.ps1

2. Installer les dépendances:

	pip install --upgrade pip
	pip install -r requirements.txt

Remarques:
- Sur Windows, l'installation de `mediapipe` peut échouer si des outils de compilation manquent. Si vous avez des erreurs, installez "Build Tools for Visual Studio" ou consultez la documentation officielle de MediaPipe.

Lancer l'application
---------------------
Depuis le répertoire du projet (contenant `Application.py`), lancez:

	streamlit run Application.py


Le navigateur devrait s'ouvrir automatiquement avec l'interface Streamlit.

Dépannage rapide
----------------
- Si vous voyez une erreur liée à OpenCV (cv2), essayez d'installer `opencv-python` ou `opencv-python-headless` selon votre environnement.
- Si `mediapipe` pose problème sur Windows, installez les Visual C++ Build Tools puis réessayez.
- Pour la capture webcam sous Windows, vérifiez que votre périphérique n'est pas utilisé par une autre application.


