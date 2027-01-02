#!/bin/bash
set -euo pipefail
export REPLICA_PASSWORD="$(openssl rand -hex 32)"
if docker volume inspect replica-test >/dev/null 2>&1 || docker inspect replica-check >/dev/null 2>&1; then
  echo 'Existing test resources detected. Use a clean runner.'
  exit 1
fi
docker volume create replica-test >/dev/null
trap 'docker rm -f replica-check >/dev/null 2>&1 || true; docker volume rm replica-test >/dev/null' EXIT
url=http://127.0.0.1:18080
auth="researcher:$REPLICA_PASSWORD"
start() {
  docker run -d --memory=480m --memory-swap=480m --cpus=1 --name replica-check -p 127.0.0.1:18080:8080 --mount source=replica-test,target=/data -e REPLICA_PASSWORD replicaai:test
  curl -fsS --retry 15 --retry-delay 2 --retry-all-errors "$url/readyz" || { docker logs replica-check; exit 1; }
  docker exec replica-check python -c 'import pathlib; assert pathlib.Path("/proc/1/status").read_text().split("Uid:")[1].split()[0]=="10001"'
}
start
test "$(curl -s -o /dev/null -w '%{http_code}' "$url/")" = 401
curl -fsS -u "$auth" "$url/" -o /dev/null
docker stats --no-stream --format 'Ready {{.MemUsage}}' replica-check
curl -fsS -u "$auth" -H 'X-Replica: 1' -H 'Content-Type: application/json' -d '{"model":"KNN","param":1,"dataset":"Iris","scale":"Raw","protocol":"Leave one out","seed":42,"target":95.33}' "$url/run" | python -c 'import json,sys; assert json.load(sys.stdin)["correct"] == 144'
docker stats --no-stream --format 'After run {{.MemUsage}}' replica-check
curl -fsS -u "$auth" -H 'X-Replica: 1' -H 'Content-Type: application/json' -d '{"title":"restartcheck","body":"retained"}' "$url/discovery/library"
docker rm -f replica-check
start
curl -fsS -u "$auth" "$url/discovery/library?q=restartcheck" | grep -q retained
docker exec replica-check python audit_release.py

# Render Free starts with a fresh filesystem and its own hostname and port.
docker rm -f replica-check
docker run -d --memory=480m --memory-swap=480m --cpus=0.1 --name replica-check \
  -p 127.0.0.1:18080:10000 -e PORT=10000 -e REPLICA_EPHEMERAL=1 \
  -e REPLICA_PUBLIC_DEMO=1 -e RENDER_EXTERNAL_HOSTNAME=lab.example.org -e REPLICA_PASSWORD replicaai:test
curl -fsS --retry 30 --retry-delay 2 --retry-all-errors "$url/readyz" || { docker logs replica-check; exit 1; }
host='Host: lab.example.org'
test "$(curl -s -o /dev/null -w '%{http_code}' -H "$host" "$url/workspace")" = 401
test "$(curl -s -o /dev/null -w '%{http_code}' -H "$host" "$url/discovery/library")" = 401
demo=$(curl -fsS -H "$host" "$url/")
grep -q 'data-demo' <<< "$demo"
grep -q '/demo/assets/tools.js' <<< "$demo"
grep -q '/demo/assets/lab.js' <<< "$demo"
grep -q '/demo/assets/marl.js' <<< "$demo"
grep -q '/demo/assets/continual.js' <<< "$demo"
grep -q '/demo/assets/federated.js' <<< "$demo"
grep -q '/demo/assets/meta.js' <<< "$demo"
grep -q '/demo/assets/ssl.js' <<< "$demo"
grep -q '/demo/assets/semi.js' <<< "$demo"
grep -q '/demo/assets/active.js' <<< "$demo"
grep -q '/demo/assets/domain.js' <<< "$demo"
grep -q '/demo/assets/xai_cnn.js.*/demo/assets/xai_math.js.*/demo/assets/xai.js' <<< "$demo"
for asset in xai_cnn.js xai_math.js xai.js xai_runner.py requirements-xai.txt xai-{MNIST,Fashion-MNIST}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in domain.js domain_runner.py requirements-domain.txt domain-{MNIST-USPS,MNIST-Optdigits,USPS-MNIST,USPS-Optdigits,Optdigits-MNIST,Optdigits-USPS}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in active.js active_runner.py requirements-active.txt active-{MNIST,Fashion-MNIST}-{25,50}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in semi.js semi_runner.py requirements-semi.txt semi-{MNIST,Fashion-MNIST}-{1,10,100}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in ssl.js ssl_runner.py requirements-ssl.txt ssl-{MNIST,Fashion-MNIST}-{Light,Strong}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in meta.js meta_runner.py requirements-meta.txt meta-{MNIST,Fashion-MNIST}-{1,5}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in federated.js federated_runner.py requirements-federated.txt federated-{MNIST,Fashion-MNIST}-{IID,Non-IID}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in continual.js continual_runner.py requirements-continual.txt continual-{Split,Permuted}{,-Cyclic}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
for asset in marl.js marl_runner.py requirements-marl.txt marl-{MAPPO-Twin,QMIX-Twin,MAPPO-RPS}-{42,5042,10042}.json; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
test "$(curl -s -o /dev/null -w '%{http_code}' -H "$host" "$url/demo/openml/id/invalid")" = 400
for asset in robotics.js robotics_runner.py FetchPush-v4.json FetchPickAndPlace-v4.json FetchPush-v4-5042.json FetchPickAndPlace-v4-10042.json spatial.js spatial_runner.py PointNet.json PointNetPlusPlus.json NeRF.json DepthAnythingV2.json detection.js detection_runner.py YOLOXNano.json DETR.json MaskR-CNN.json SAM.json video.js video_runner.py VideoMAE.json TimeSformer.json speech.js speech_runner.py WhisperTiny-clean.json Wav2Vec2KS-ks.json sample-clean-1.wav forecast.js forecast_runner.py ETTh1-LSTM.json ETTh2-PatchTST.json graph.js graph_runner.py Cora-GCN-Node.json CiteSeer-GraphSAGE-Link.json rl.js rl_runner.py rl_PPO.json rl_DQN.json rl_SAC.json diffusion.js diffusion_runner.py diffusion_example.json image-000.png vision.js vision_runner.py vision_example.json llm.js llm_example.json llm_runner.py deep.js deep_examples.json deep_runner.py datasets.js lab.js lab-worker.js replay.py pyodide.asm.wasm; do
  curl -fsS -H "$host" "$url/demo/assets/$asset" -o /dev/null
done
curl -fsS -H "$host" "$url/demo/assets/pdf.worker.mjs" -o /dev/null
page=$(curl -fsS -H "$host" -u "$auth" "$url/workspace")
grep -q 'Temporary workspace' <<< "$page"
curl -fsS -H "$host" -u "$auth" "$url/discovery/library?q=restartcheck" | python -c 'import json,sys; assert json.load(sys.stdin)["count"] == 0'
curl -fsS -H "$host" -H 'X-Replica: 1' -H 'Content-Type: application/json' -d '{"model":"KNN","param":1,"dataset":"Iris","scale":"Raw","protocol":"Leave one out","seed":42,"target":95.33}' "$url/demo/run" | python -c 'import json,sys; assert json.load(sys.stdin)["correct"] == 144'
docker stats --no-stream --format 'Temporary workspace {{.MemUsage}}' replica-check
cfg='{"model":"KNN","param":1,"dataset":"Iris","scale":"Raw","protocol":"Leave one out","seed":42,"target":95.33}'
for operation in generate verify investigate optimize; do
  sleep 1
  curl --max-time 130 -fsS -H "$host" -H 'X-Replica: 1' -H 'Content-Type: application/json' -d "$cfg" "$url/demo/tools/$operation" |
    python -c 'import json,sys; r=json.load(sys.stdin); assert {"generate":"archive","verify":"passed","investigate":"agents","optimize":"trials"}[sys.argv[1]] in r and r.get("passed", True); print(sys.argv[1],"OK")' "$operation"
done
docker stats --no-stream --format 'After verification and search {{.MemUsage}}' replica-check
