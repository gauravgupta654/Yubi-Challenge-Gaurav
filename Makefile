.PHONY: build run test

build:
	docker build -t yubi-p2 .

run: build
	docker run --rm yubi-p2

test:
	pytest -q