# Build in a temporary context containing the publisher-verified singularity.deb.
FROM synthetic-video-runtime:pilot-amd64
COPY singularity.deb /tmp/singularity.deb
RUN echo '66c9b5c722941414cd95397b69485114895d7f9faffab439741807627ee0874b  /tmp/singularity.deb' | sha256sum --check \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends /tmp/singularity.deb \
    && rm -rf /var/lib/apt/lists/* /tmp/singularity.deb
