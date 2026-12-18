# The cortiq Linux release is built on a current Ubuntu and needs glibc 2.43.
FROM ubuntu:26.04

ARG CORTIQ_VERSION=v0.9.51
ARG CORTIQ_SHA256=4f74799604c9443e4f9ebef7c1b995853a9c348788299981dc71ee3d8a141495
ARG MODEL_FILE=embryo-340m-alpha-tools-q8_2f.cmf
ARG MODEL_REVISION=847c1c0157bf1eb656cc7a8bd6c281d267f545e1
ARG MODEL_SHA256=f93453b6013c236d0adf796bc8ca67f9763549b1ca92b59d7c42eecaefee1538

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && curl --fail --location --retry 3 -o /tmp/cortiq.tar.gz \
       "https://github.com/infosave2007/cmf/releases/download/${CORTIQ_VERSION}/cortiq-x86_64-unknown-linux-gnu.tar.gz" \
    && echo "${CORTIQ_SHA256}  /tmp/cortiq.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/cortiq.tar.gz -C /usr/local/bin cortiq \
    && rm /tmp/cortiq.tar.gz \
    && cortiq --version \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir nltk==3.10.4 langdetect==1.0.9 absl-py==2.5.1 immutabledict==4.3.1 \
    && (userdel --remove ubuntu 2>/dev/null || true) \
    && useradd --create-home --uid 1000 user

USER user
WORKDIR /home/user/app
ENV PATH=/opt/venv/bin:$PATH HOME=/home/user PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    CORTIQ_BIN=/usr/local/bin/cortiq CMF_MODEL=/home/user/app/model.cmf PORT=7860 \
    NLTK_DATA=/home/user/nltk_data

RUN python -c "import nltk; [nltk.download(p, download_dir='/home/user/nltk_data', quiet=True, raise_on_error=True) for p in ('punkt', 'punkt_tab')]" \
    && curl --fail --location --retry 3 -o model.cmf \
      "https://huggingface.co/infosave/Embryo-340M-cmf/resolve/${MODEL_REVISION}/${MODEL_FILE}" \
    && echo "${MODEL_SHA256}  model.cmf" | sha256sum -c -

COPY --chown=user:user app.py checks.py probes.py tablebook.py topics.json test_probes.py test_tablebook.py evaluate_probes.py probe_results.json sync_assets.py Dockerfile tests.json tests.public.json ./
COPY --chown=user:user roles ./roles
COPY --chown=user:user ifeval_pkg ./ifeval_pkg
RUN python sync_assets.py && python -m unittest test_probes test_tablebook && (cd roles && sha256sum -c SHA256SUMS && python -m unittest test_roles)
COPY --chown=user:user index.html style.css app.js chat.js lab.css lab.js memory.css memory.js quantity80.json benchmarks.json ./
EXPOSE 7860
CMD ["python", "app.py"]
