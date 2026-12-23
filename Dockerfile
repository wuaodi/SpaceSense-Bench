# SpaceSense-Bench toolkit: converters, visualisers and data checks (CPU only).
#
#   docker build -t spacesense .
#
# Default: the README commands on data_example, the unit tests and independent
# checks of the output. No download, about one minute. Ends with [demo] RESULT.
#   docker run --rm spacesense
#
# The same with fixed satellite names (docker/patches/satellite_names.patch):
#   docker run --rm -e FIX_NAMES=1 spacesense
#
# Archives from Hugging Face, unpacked so that <data>/<satellite>/... exists
# (the converters need roughly as much free space again for their output):
#   docker run --rm -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out spacesense \
#     docker/demo/run_demo.sh /data
#
# A visualiser (then open http://localhost:5001):
#   docker run --rm -p 5001:5001 spacesense \
#     python SpaceSense-Toolkit/visualize/raw_data_web_visualizer.py --raw-data data_example
FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 patch \
    && rm -rf /var/lib/apt/lists/*

# requirements.txt gives only lower bounds: these are the versions tested.
# pandas is needed by validate/check_dataset_scale.py, scipy by docker/demo.
RUN pip install --no-cache-dir \
    numpy==1.26.4 opencv-python==4.10.0.84 Pillow==11.0.0 tqdm==4.67.1 \
    matplotlib==3.9.2 flask==3.1.0 pandas==2.2.3 scipy==1.14.1

RUN useradd --create-home spacesense
WORKDIR /opt/spacesense
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=spacesense:spacesense . .

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
USER spacesense
CMD ["docker/demo/run_demo.sh"]
