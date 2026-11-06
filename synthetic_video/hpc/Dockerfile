FROM ubuntu:22.04
ENV PYTHONUNBUFFERED=1 LC_ALL=C.UTF-8
COPY hpc/configure_apt.sh hpc/install_runtime.sh hpc/check_runtime.sh /opt/synthetic-video/
RUN sh /opt/synthetic-video/install_runtime.sh && sh /opt/synthetic-video/check_runtime.sh
CMD ["sh", "/opt/synthetic-video/check_runtime.sh"]
