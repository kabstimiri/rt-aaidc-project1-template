import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT_DIR, 'config')
DATA_DIR = os.path.join(ROOT_DIR, 'data')
ENV_DIR = os.path.join(ROOT_DIR, '.env')
PUBLICATION_PATH = os.path.join(DATA_DIR, 'project_1_publications.json')
CHROMA_DB_PATH = os.path.join(ROOT_DIR, 'chroma_db')

print(ROOT_DIR)