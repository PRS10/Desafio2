# Ambiente fixo para correr o pipeline em qualquer sistema (Mac, Windows, Linux). Ver COMO_CORRER.md.
# O código e os dados NÃO entram na imagem: a pasta do projeto é montada em /projeto pelo docker-compose,
# por isso os resultados aparecem diretamente em results/ e dataset/processed/.
FROM python:3.12-slim

# libgomp1: OpenMP para o LightGBM (no Mac seria o "brew install libomp")
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# PYTHON: usado pelo run_all.sh; NO_LATEX: as figuras usam a fonte do matplotlib (a imagem não tem LaTeX)
ENV PYTHON=python \
    NO_LATEX=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONUNBUFFERED=1

WORKDIR /projeto
ENTRYPOINT ["./run_all.sh"]
