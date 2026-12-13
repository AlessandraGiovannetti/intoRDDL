# Immagine base: quella costruita col Dockerfile di PROST
#   docker build -t prost-base -f Dockerfile.prost .
FROM prost-base

WORKDIR /app

# Dipendenze Python del progetto (layer separato per sfruttare la cache)
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# JaxPlan (pyRDDLGym-jax) in un ambiente separato: richiede Python >= 3.12,
# numpy 2 e pyRDDLGym >= 3.0, mentre l'immagine PROST (Ubuntu 22.04) ha
# Python 3.10 e il pyRDDLGym patchato per PROST. main.py lancia src/run_jax.py
# con $JAXPLAN_PYTHON. I commit sono quelli testati in locale; per aggiornarli:
#   docker build --build-arg PYRDDLGYM_JAX_REF=<commit> -t intordd .
ARG PYRDDLGYM_REF=9a6ffc651cec61e5b6898c18902cb48c9613fd61
ARG PYRDDLGYM_JAX_REF=e4bfe700dd6ab9275175a68fc46d66de513834ac
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_HTTP_TIMEOUT=300 \
    UV_NO_CACHE=1
# uv (binario ufficiale), poi Python 3.12, poi i pacchetti: passi separati, così
# se il build fallisce si vede quale
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
RUN uv python install 3.12 && uv venv --clear --python 3.12 /opt/jaxplan
RUN uv pip install --python /opt/jaxplan/bin/python \
      "pyRDDLGym @ git+https://github.com/pyrddlgym-project/pyRDDLGym.git@${PYRDDLGYM_REF}" \
      "pyRDDLGym-jax @ git+https://github.com/pyrddlgym-project/pyRDDLGym-jax.git@${PYRDDLGYM_JAX_REF}"
RUN /opt/jaxplan/bin/python -c "import pyRDDLGym_jax, jax; print('JaxPlan', pyRDDLGym_jax.__version__, 'jax', jax.__version__)"
ENV JAXPLAN_PYTHON=/opt/jaxplan/bin/python

# Codice del progetto (ricordati: git submodule update --init prima del build,
# così ProcessPilot finisce nell'immagine)
COPY . .

# Sostituisce i path assoluti di Windows con quelli del container
RUN grep -rlI "C:/Users/alegi/Desktop/intoRDDL" /app --include="*.py" \
    | xargs -r sed -i 's#C:/Users/alegi/Desktop/intoRDDL#/app#g'

# Sovrascrive l'ENTRYPOINT di PROST (prost.sh).
# Con ENTRYPOINT in forma exec, gli argomenti di 'docker run' vengono
# passati a main.py: docker run intordd --dataset sepsis_preprocessed
ENTRYPOINT ["python", "main.py"]