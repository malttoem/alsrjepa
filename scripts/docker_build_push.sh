#!/bin/bash
# Build and push Docker image to registry
# Usage: ./scripts/docker_build_push.sh <registry> <image_name> <tag>

set -e

REGISTRY=${1:-docker.io}
IMAGE_NAME=${2:-alsrjepa}
TAG=${3:-latest}

FULL_IMAGE="${REGISTRY}/${IMAGE_NAME}:${TAG}"

echo "Building Docker image: ${FULL_IMAGE}"

# Build development image
docker build \
  -t "${REGISTRY}/${IMAGE_NAME}:${TAG}-dev" \
  -f Dockerfile \
  --target development \
  .

# Build production image
docker build \
  -t "${FULL_IMAGE}" \
  -f Dockerfile \
  --target production \
  .

echo "Tagging images..."
docker tag "${REGISTRY}/${IMAGE_NAME}:${TAG}-dev" "${REGISTRY}/${IMAGE_NAME}:dev-latest"
docker tag "${FULL_IMAGE}" "${REGISTRY}/${IMAGE_NAME}:latest"

echo "Pushing to registry: ${REGISTRY}"
docker push "${REGISTRY}/${IMAGE_NAME}:${TAG}-dev"
docker push "${FULL_IMAGE}"
docker push "${REGISTRY}/${IMAGE_NAME}:dev-latest"
docker push "${REGISTRY}/${IMAGE_NAME}:latest"

echo "✓ Docker images built and pushed successfully!"
echo "  Production: ${FULL_IMAGE}"
echo "  Development: ${REGISTRY}/${IMAGE_NAME}:${TAG}-dev"
