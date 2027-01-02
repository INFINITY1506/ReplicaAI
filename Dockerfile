FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 REPLICA_CONTAINER=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/data
WORKDIR /srv
COPY requirements-validation.txt requirements-production.txt ./
RUN pip install --no-cache-dir -r requirements-production.txt && pip check
COPY pdf_assets.py ./
RUN python pdf_assets.py
COPY runtime_assets.py ./
RUN python runtime_assets.py
COPY *.py *.js index.html deep_examples.json llm_example.json vision_example.json ./
COPY speech_pilots /srv/speech_pilots/
COPY video_pilots /srv/video_pilots/
COPY detection_pilots /srv/detection_pilots/
COPY robotics_pilots /srv/robotics_pilots/
COPY vla_pilots /srv/vla_pilots/
COPY world_pilots /srv/world_pilots/
COPY marl_pilots /srv/marl_pilots/
COPY continual_pilots /srv/continual_pilots/
COPY federated_pilots /srv/federated_pilots/
COPY requirements-federated.txt ./
COPY meta_pilots /srv/meta_pilots/
COPY requirements-meta.txt ./
COPY ssl_pilots /srv/ssl_pilots/
COPY requirements-ssl.txt ./
COPY semi_pilots /srv/semi_pilots/
COPY requirements-semi.txt ./
COPY active_pilots /srv/active_pilots/
COPY requirements-active.txt ./
COPY domain_pilots /srv/domain_pilots/
COPY requirements-domain.txt ./
COPY xai_pilots /srv/xai_pilots/
COPY requirements-xai.txt ./
COPY requirements-continual.txt ./
COPY requirements-marl.txt ./
COPY requirements-world.txt ./
COPY spatial_pilots /srv/spatial_pilots/
COPY forecast_pilots /srv/forecast_pilots/
COPY graph_pilots /srv/graph_pilots/
COPY rl_pilots /srv/rl_pilots/
COPY diffusion_pilot /srv/diffusion_pilot/
COPY semantic_run /srv/semantic_run/
COPY studies /seed/studies/
COPY discoveries /seed/discoveries/
RUN for d in discoveries studies research_runs runs benchmarks .corpus .mnist; do ln -s /data/$d /srv/$d; done
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8080')+'/readyz',timeout=3)"
CMD ["python","-I","-c","import runpy; runpy.run_path('container_start.py')"]
