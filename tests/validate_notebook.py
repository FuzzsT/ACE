"""Static notebook validation; no models, networking, CUDA, or Colab required."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
nb = json.loads((root / "ACE_Music_Colab.ipynb").read_text())
assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
code = []
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        text = "".join(cell["source"])
        code.append(ast.parse(text, filename=f"cell-{i}"))
        assert cell["execution_count"] is None and not cell["outputs"]

func = next(node for tree in code for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "choose_profile")
space = {}
exec(compile(ast.Module(body=[func], type_ignores=[]), "<profile>", "exec"), space)
choose = space["choose_profile"]
def g(free, cap):
    return {"free": free, "cap": cap}
assert choose(g(15000, "7.5"), "auto") == {
    "name": "safe-int4", "precision": "int4", "staged": True, "low": True, "dtype": "float16"}
assert choose(g(22000, "8.9"), "auto")["precision"] == "int8"
assert choose(g(39000, "8.0"), "auto")["precision"] == "bf16"
assert choose(g(79000, "9.0"), "safe-int4")["staged"]
stream = choose(g(15000, "7.5"), "stream-int4")
assert stream["precision"] == "int4" and stream["dtype"] == "float16" and not stream["staged"] and stream["low"]
try:
    choose(g(10000, "7.5"), "stream-int4")
except ValueError:
    pass
else:
    raise AssertionError("stream-int4 requires at least 12 GiB free")
try:
    choose(g(15000, "7.5"), "high-bf16")
except ValueError:
    pass
else:
    raise AssertionError("T4 must reject high-bf16")
assert "https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Music_Colab.ipynb" in (root/"README.md").read_text()
print(f"OK: {len(code)} Python cells compile via AST; 7 GPU policy cases; Colab link.")

# Verify independent one-click launcher (no GPU or network needed).
one=json.loads((root/"ACE_Music_OneClick.ipynb").read_text())
assert one["metadata"]["accelerator"]=="GPU"
start_cells=[c for c in one["cells"] if c["cell_type"]=="code"]
assert len(start_cells)==1
start_text="".join(start_cells[0]["source"])
start_tree=ast.parse(start_text,filename="one-click")
assert start_cells[0]["execution_count"] is None and not start_cells[0]["outputs"]
assert "google.colab.kernel.proxyPort" in start_text and "frame.src=url" in start_text
assert "serve_kernel_port_as_window" not in start_text
assert "prepare(profile,WITH_DSPARK)" in start_text and "_show_ace()" in start_text
assert "ACE_Music_OneClick.ipynb" in (root/"README.md").read_text()
print("OK: single START cell parses, setup/start and private proxy link are present.")

# Verify the real One Click policy separately (it intentionally differs from quality auto).
fast_func=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="choose_profile")
fast_space={}
exec(compile(ast.Module(body=[fast_func],type_ignores=[]),"<one-click-profile>","exec"),fast_space)
fast=fast_space["choose_profile"]
assert fast(g(15000,"7.5"),"fast-auto")=={"name":"gpu-first-int4","precision":"int4","staged":True,"low":False,"dtype":"float16"}
assert fast(g(15000,"7.5"),"stream-int4")["name"]=="stream-int4"
assert fast(g(10000,"7.5"),"fast-auto")["name"]=="safe-int4"
assert fast(g(22000,"8.9"),"fast-auto")["name"]=="fast-int4"
assert fast(g(39000,"8.0"),"fast-auto")["precision"]=="int4"
assert fast(g(79000,"9.0"),"fast-fp8")["precision"]=="fp8"
assert fast(g(22000,"8.9"),"fast-fp8")["precision"]=="fp8"
assert fast(g(39000,"8.0"),"auto")["precision"]=="bf16"
for card,mode in [(g(39000,"8.0"),"fast-fp8"),(g(15000,"7.5"),"fast-fp8"),(g(10000,"8.9"),"fast-fp8"),(g(15000,"7.5"),"fast-int4")]:
    try:
        fast(card,mode)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Must reject {mode} on {card}")
assert "VLLM_CACHE_ROOT" in start_text and "save_compile_cache(profile)" in start_text
assert "PERSIST_MODELS = True" in start_text and "PERSIST_COMPILE_CACHE = True" in start_text
print("OK: 11 Fast Auto/FP8 policy cases and persistent model/compiler cache wiring.")

# Session origins are returned by Colab and can change on reconnect.
import re
from urllib.parse import urlparse
from uuid import uuid4
proxy_func=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="_validated_colab_proxy")
proxy_ns={"re":re,"urlparse":urlparse}
exec(compile(ast.Module(body=[proxy_func],type_ignores=[]),"<colab-proxy>","exec"),proxy_ns)
validate=proxy_ns["_validated_colab_proxy"]
# Randomized session names, different formats, different port, no embedded port,
# and URL path/query. These are synthetic inputs, not configured servers.
sessions=[uuid4().hex for _ in range(5)]
samples=[
    f"https://{sessions[0]}-colab.googleusercontent.com/",
    f"https://{sessions[1]}.colab.googleusercontent.com/",
    f"https://{sessions[2]}.googleusercontent.com:8443/path?route=dynamic",
    f"https://{sessions[3]}.colab.research.google.com/proxy/",
    f"https://{sessions[4]}.prod.r.colab.dev/",
]
for address in samples:
    assert validate(address)==(address,urlparse(address).hostname)
assert len({validate(address)[1] for address in samples})==len(samples)
for bad in (f"http://{sessions[0]}-colab.googleusercontent.com/",
            f"https://{sessions[0]}-colab.googleusercontent.com.evil.example/",
            "https://evil.example/", "https://googleusercontent.com/",
            f"https://evil@{sessions[0]}-colab.googleusercontent.com/",
            f"https://{sessions[0]}-colab.googleusercontent.com:99999/",
            "https://bad_label.googleusercontent.com/", "", None):
    try:
        validate(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Must reject {bad}")
assert 'ENV["ACEMUSIC_ALLOWED_HOSTS"]=PROXY_HOST' in start_text
assert '_ace_api("/api/identity",host)' in start_text
assert 'status.get("running")==[]' in start_text
assert "proxyPort({int(proxy_port)}" in start_text
print("OK: 14 dynamic proxy validation cases including colab.dev; distinct reconnect hosts and idle-only restart.")

# Blackwell G4 is detected by compute capability, not a server name.
assert fast(g(80000,"12.0"),"fast-auto")["name"]=="fast-int4"
assert fast(g(80000,"12.0"),"fast-mxfp8")["precision"]=="mxfp8"
try:
    fast(g(79000,"9.0"),"fast-mxfp8")
except ValueError:
    pass
else:
    raise AssertionError("MXFP8 trial is restricted to Blackwell.")
# A live Python kernel retries transient frontend failures, but no endless waits.
retry_func=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="_get_colab_proxy")
class FakeOutput:
    def __init__(self,fail_count):
        self.fail_count=fail_count
        self.calls=0
    def eval_js(self,script,timeout_sec):
        self.calls+=1
        assert timeout_sec==15
        if self.calls<=self.fail_count:
            raise RuntimeError("await connected: disconnected")
        return samples[-1]
class FakeTime:
    @staticmethod
    def sleep(seconds):
        assert seconds in (2,4)
retry_ns={"USE_WEB_UI":True,"PORT":23765,"output":FakeOutput(2),"time":FakeTime(),"_validated_colab_proxy":validate}
exec(compile(ast.Module(body=[retry_func],type_ignores=[]),"<colab-retry>","exec"),retry_ns)
assert retry_ns["_get_colab_proxy"]()==validate(samples[-1])
assert retry_ns["output"].calls==3
retry_ns["output"]=FakeOutput(5)
assert retry_ns["_get_colab_proxy"]()==(None,None)
assert retry_ns["output"].calls==3
print("OK: G4 profile gates and bounded frontend disconnect recovery.")

# SheetSage2 installation should never modify or execute a Drive-based .venv.
import tempfile
import time
import hashlib
from types import SimpleNamespace
import subprocess
sheet_func=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="install_sheet_runtime")
with tempfile.TemporaryDirectory() as td:
    root=Path(td)/"runtime"
    models=Path(td)/"drive"/"models"
    weights=models/"sheetsage2"
    for folder in (weights/"SheetSage2",weights/"MERT-v2-FullSong",weights/".venv",root):
        folder.mkdir(parents=True,exist_ok=True)
    (weights/"SheetSage2"/"requirements.txt").write_text("test-only")
    (weights/".venv"/"sentinel").write_text("must not delete")
    calls=[]
    def fake_logged(args,name,env,check=True):
        calls.append((list(map(str,args)),name))
        if name=="addon-sheetsage2-venv":
            target=Path(args[-1])
            (target/"bin").mkdir(parents=True)
            (target/"bin"/"python").write_text("fake test interpreter")
        return 0
    ns={"INSTALL_SHEETSAGE2":True,"MODELS":models,"ROOT":root,"ENV":{},"LOG":root,
        "gpu":{"cap":"7.5"},"commit":"test","time":time,"subprocess":subprocess,
        "shutil":SimpleNamespace(which=lambda name:"/usr/bin/uv"),
        "hashlib":hashlib,"json":json,"capture":lambda args:"3.11.18",
        "atomic_json":lambda p,x:p.write_text(json.dumps(x)),
        "ace_args":lambda action,p:[action,"--models",str(models)],"logged":fake_logged}
    exec(compile(ast.Module(body=[sheet_func],type_ignores=[]),"<local-sheet-runtime>","exec"),ns)
    install=ns["install_sheet_runtime"]
    out=install({"precision":"int4"})
    assert out==root/"sheetsage2-runtime"
    assert (out/"SheetSage2").resolve()==weights/"SheetSage2"
    assert (out/".venv"/"bin"/"python").is_file()
    assert (weights/".venv"/"sentinel").read_text()=="must not delete"
    assert all(str(weights/".venv") not in arg for args,name in calls for arg in args)
    assert any(name=="addon-sheetsage2-venv" for args,name in calls)
    calls.clear()
    assert install({"precision":"int4"})==out
    assert not any(name=="addon-sheetsage2-venv" for args,name in calls)
    current=json.loads((out/"ready").read_text())
    assert current["schema"]==2 and current["python"]=="3.11.18"
    assert current["requirements_sha256"]==hashlib.sha256((weights/"SheetSage2"/"requirements.txt").read_bytes()).hexdigest()
    (out/"ready").write_text("test-7.5")
    calls.clear()
    assert install({"precision":"int4"})==out
    assert not any(name=="addon-sheetsage2-venv" for args,name in calls)
    assert json.loads((out/"ready").read_text())["schema"]==2
    (weights/"SheetSage2"/"requirements.txt").write_text("changed synthetic requirements")
    calls.clear()
    assert install({"precision":"int4"})==out
    assert any(name=="addon-sheetsage2-venv" for args,name in calls)
    assert list(out.glob(".venv.previous-*"))
    assert (weights/".venv"/"sentinel").read_text()=="must not delete"
    ns["logged"]=lambda args,name,env,check=True:1 if name=="addon-sheetsage2-weights" else 0
    assert install({"precision":"int4"}) is None
# The main setup does not pass --sheetsage2 and remains independent.
prep=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="prepare")
assert "--sheetsage2" not in ast.unparse(prep)
assert "addon-sheetsage2-register" in start_text
assert 'response.status==200 and "text/html"' in start_text
print("OK: local SheetSage2 venv, preserved Drive sentinel, cached reuse, optional failure independence and HTML verification.")

# Versioned recovery URL is a verified snapshot of the fixed One Click cell.
v3=json.loads((Path(__file__).resolve().parents[1]/"ACE_Music_OneClick_V3.ipynb").read_text())
v3_code=[c for c in v3["cells"] if c["cell_type"]=="code"]
assert len(v3_code)==1 and not v3_code[0]["outputs"]
v3_text="".join(v3_code[0]["source"])
ast.parse(v3_text,filename="recovery-v3")
assert "ACE COLAB V3" in v3_text and "sheetsage2-runtime" in v3_text and '".colab.dev"' in v3_text
assert "inny format domeny proxy" not in v3_text
assert "setup --sheetsage2" not in ast.unparse(prep)
print("OK: V3 recovery notebook has the local add-on and dynamic proxy fixes.")

# Exercise the exact V3 and legacy notebook recovery function using fake services.
# They must remain identical except the banner/title.
def normalized_one_click(text):
    return "\n".join(line for line in text.splitlines()
                       if not line.startswith("#@title") and not line.startswith('print("ACE COLAB V3'))
assert normalized_one_click(start_text)==normalized_one_click(v3_text)
for source in (start_text,v3_text):
    tree=ast.parse(source)
    func=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=="_refresh_proxy_if_needed")
    test_code=compile(ast.Module(body=[func],type_ignores=[]),"<proxy-refresh>","exec")
    class Clock:
        @staticmethod
        def monotonic(): return 123
    def scenario(old_ok,new_ok,idle,force=False,same_host=False,fail=False):
        first="old.proxy.colab.dev"
        second=first if same_host else "new.proxy.colab.dev"
        state={"allowed":set([first] if old_ok else []) | set([second] if new_ok else []),"refresh":0,"stop":0,"start":0}
        env={"ACEMUSIC_ALLOWED_HOSTS":first}
        def fetch():
            state["refresh"]+=1
            return "https://"+second+"/",second
        def stop():
            state["stop"]+=1
        def start(profile,drafter):
            state["start"]+=1
            if fail:return 1
            state["allowed"].add(env["ACEMUSIC_ALLOWED_HOSTS"])
            return 0
        ns={"PROXY_URL":"https://"+first+"/","PROXY_HOST":first,"PROXY_CHECK_TIME":0,
            "ENV":env,"profile":{"name":"fast-int4"},"WITH_DSPARK":False,
            "_proxy_allowed":lambda host:host in state["allowed"],"_get_colab_proxy":fetch,
            "stop_ace":stop,"start":start,"_ace_idle_for_proxy_restart":lambda:idle,"time":Clock()}
        exec(test_code,ns)
        ok=ns["_refresh_proxy_if_needed"](force)
        return ok,state,ns
    ok,state,ns=scenario(True,False,True)
    assert ok and state["refresh"]==0 and state["stop"]==0
    ok,state,ns=scenario(False,True,True)
    assert ok and state["refresh"]==1 and state["stop"]==0 and ns["PROXY_HOST"]=="new.proxy.colab.dev"
    ok,state,ns=scenario(False,False,False)
    assert not ok and state["stop"]==0
    ok,state,ns=scenario(False,False,True)
    assert ok and state["stop"]==1 and state["start"]==1 and ns["ENV"]["ACEMUSIC_ALLOWED_HOSTS"]=="new.proxy.colab.dev"
    ok,state,ns=scenario(True,False,True,force=True)
    assert ok and state["refresh"]==1 and state["stop"]==1
    ok,state,ns=scenario(False,False,True,same_host=True)
    assert not ok and state["stop"]==0
    ok,state,ns=scenario(False,False,True,fail=True)
    assert not ok and state["stop"]==1 and state["start"]==1 and ns["ENV"]["ACEMUSIC_ALLOWED_HOSTS"]=="old.proxy.colab.dev"
assert "ACE_Music_OneClick_V3.ipynb" in (Path(__file__).resolve().parents[1]/".github/workflows/validate.yml").read_text()
assert "ACE_Music_OneClick_V3.ipynb" in (Path(__file__).resolve().parents[1]/"README.md").read_text()
print("OK: 14 behavioral cases across both notebooks; exact host, no duplicate restart, busy-service guard, V3 CI path and README.")

# Exercise the real loopback HTTP gateway with a simulated Colab relay whose
# internal Host differs from the public URL. No external network or GPU.
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import http.client
import threading
import secrets
import hmac
import ipaddress
from urllib.parse import urlsplit,urlunsplit
test_tree=ast.parse(v3_text)
gateway_defs=[node for node in test_tree.body if isinstance(node,ast.FunctionDef)
              and node.name in ("_gateway_host","_make_private_gateway","_read_gateway_chunks","_studio_asset_response","_studio_patches","_gateway_timeout","_gateway_reusable","_batch_download_options","_is_model_progress","_ace_runtime_sample","_ace_ram_breakdown","_gpu_first_supported","_ace_wave_header","_ace_audio_ranges","_ace_audio_http_range","_ace_audio_bytes","_ace_upload_source")]
gateway_ns={"re":re,"urlsplit":urlsplit,"BaseHTTPRequestHandler":BaseHTTPRequestHandler,
            "ThreadingHTTPServer":ThreadingHTTPServer,"http":http,"threading":threading,
            "secrets":secrets,"hmac":hmac,"ipaddress":ipaddress,"json":json,"tempfile":tempfile,"time":__import__("time"),"subprocess":__import__("subprocess"),"os":__import__("os"),"Path":Path}
exec(compile(ast.Module(body=gateway_defs,type_ignores=[]),"<private-gateway>","exec"),gateway_ns)
observed=[]
class FakeACE(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def answer(self):
        expected=f"127.0.0.1:{self.server.server_port}"
        seen=dict(self.headers.items())
        observed.append(seen)
        valid=seen.get("Host")==expected and not any(k.lower() in ("cookie","authorization","x-colab-runtime-proxy-token") for k in seen)
        if self.command=="POST":
            valid=valid and seen.get("Origin")=="http://"+expected
            self.rfile.read(int(seen.get("Content-Length","0")))
        if self.path=="/api/library/upload":
            normalized={k.lower():v for k,v in seen.items()}
            valid=valid and normalized.get("x-filename")=="original%20demo.flac" and normalized.get("x-workspace")=="demo%20space"
        partial=(self.path=="/audio-demo" and seen.get("Range")=="bytes=0-2")
        data=b"abc" if valid and partial else (b"<html>ACE</html>" if valid else b"Host not allowed")
        if valid and self.path=="/app.js":data=b"original-js"
        if valid and self.path=="/visuals-tab.js":data=b"changed-js!"
        self.send_response(206 if valid and partial else (200 if valid else 403))
        if valid and partial:self.send_header("Content-Range","bytes 0-2/9")
        self.send_header("Content-Type","text/html")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        if self.command!="HEAD":self.wfile.write(data)
    do_GET=do_POST=do_HEAD=answer
backend=ThreadingHTTPServer(("127.0.0.1",0),FakeACE)
bus=threading.Thread(target=backend.serve_forever,daemon=True);bus.start()
relay,state,probe=gateway_ns["_make_private_gateway"](backend.server_port,studio_assets={
    "/app.js":(b"original-js",b"patched-longer-js"),"/visuals-tab.js":(b"original-js",b"unused")})
state["origin"]="https://dynamic.public.prod.r.colab.dev"
state["root_url"]=state["origin"]+"/"
response_headers={}
def ask(method,path,host="actual.relay.internal:8080",headers=None,body=None,encode_chunked=False):
    conn=http.client.HTTPConnection("127.0.0.1",relay.server_port,timeout=5)
    hdr={"Host":host}
    if headers:hdr.update(headers)
    conn.request(method,path,body=body,headers=hdr,encode_chunked=encode_chunked)
    ans=conn.getresponse()
    response_headers.clear();response_headers.update(dict(ans.getheaders()))
    result=ans.status,ans.read()
    conn.close()
    return result
try:
    assert ask("GET","/")[0]==403
    assert ask("GET","/__ace_connect/wrong")[0]==403
    assert ask("GET",probe)[0]==303 and state["verified"] is True
    assert state["host"]=="actual.relay.internal:8080"
    assert ask("GET","/")== (200,b"<html>ACE</html>")
    real_sample=gateway_ns["_ace_runtime_sample"]
    samples=[]
    def mock_sample():
        samples.append(1)
        return {"gpu":[{"name":"synthetic GPU","used_mib":2048,"total_mib":15360,"util":42}],"ram_available_mib":8192,"cpu_load_1m":1.5}
    gateway_ns["_ace_runtime_sample"]=mock_sample
    before=len(observed)
    for _ in range(2):
        status,body=ask("GET","/__ace_health")
        assert status==200 and json.loads(body)["gpu"][0]["util"]==42
    assert len(samples)==1 and len(observed)==before
    assert ask("GET","/__ace_health",host="other.relay.internal")[0]==403
    assert ask("GET","/__ace_health",headers={"Origin":"https://evil.example"})[0]==403
    assert ask("GET","/__ace_health?x=1")[0]==405
    assert ask("POST","/__ace_health",headers={"Origin":state["origin"]},body=b"{}")[0]==405
    gateway_ns["_ace_runtime_sample"]=real_sample
    assert ask("GET","/",host="other.relay.internal")[0]==403
    assert ask("POST","/api/sessions",headers={"Origin":"https://evil.example","Content-Type":"application/json"},body=b"{}")[0]==403
    assert ask("POST","/api/sessions",headers={"Content-Type":"application/json"},body=b"{}")[0]==403
    assert ask("POST","/api/sessions",headers={"Origin":state["origin"],"Content-Type":"application/json","Cookie":"never-forward","Authorization":"secret","X-Colab-Runtime-Proxy-Token":"private"},body=b"{}")[0]==200
    assert ask("POST","/api/sessions",headers={"Sec-Fetch-Site":"same-origin","Content-Type":"application/json"},body=b"{}")[0]==200
    assert ask("POST","/api/sessions",headers={"Origin":state["origin"],"Content-Type":"application/json","Transfer-Encoding":"chunked"},body=iter([b"{",b"}"]),encode_chunked=True)[0]==200
    assert ask("POST","/api/sessions",headers={"Origin":state["origin"],"Transfer-Encoding":"chunked","Content-Length":"5"},body=b"0\r\n\r\n")[0]==400
    assert ask("POST","/api/sessions",headers={"Origin":state["origin"],"Transfer-Encoding":"chunked"},body=b"ZZ\r\n",encode_chunked=False)[0]==400
    assert ask("GET",probe,host="other.relay.internal")[0]==403
    assert ask("POST","/api/library/upload",headers={"Origin":state["origin"],"Content-Type":"audio/flac","X-Filename":"original%20demo.flac","X-Workspace":"demo%20space"},body=b"synthetic test")[0]==200
    assert ask("GET","/audio-demo",headers={"Range":"bytes=0-2"})==(206,b"abc")
    assert response_headers.get("Content-Range")=="bytes 0-2/9"
    assert ask("HEAD","/")== (200,b"")
    assert ask("GET","/app.js",headers={"If-None-Match":"old"})==(200,b"patched-longer-js")
    assert response_headers["Content-Length"]==str(len(b"patched-longer-js")) and response_headers["Cache-Control"]=="no-store"
    assert ask("GET","/visuals-tab.js")== (200,b"changed-js!")
    backend.shutdown();backend.server_close()
    assert ask("GET","/")[0]==502
finally:
    relay.shutdown();relay.server_close()
    backend.shutdown();backend.server_close()
assert len(observed)==9
v4=json.loads((Path(__file__).resolve().parents[1]/"ACE_Music_OneClick_V4.ipynb").read_text())
v4_text="".join(next(c for c in v4["cells"] if c["cell_type"]=="code")["source"])
ast.parse(v4_text,filename="private-gateway-v4")
assert "ACE COLAB V4" in v4_text and "USE_PRIVATE_GATEWAY = True" in v4_text
assert normalized_one_click(v3_text).replace('print("ACE COLAB V4 — PRIVATE GATEWAY | LOCAL SHEETSAGE2 | FAST RESTART",flush=True)','') == "\n".join(line for line in v4_text.splitlines() if not line.startswith("#@title") and not line.startswith('print("ACE COLAB V4'))
print("OK: actual HTTP relay Host mismatch fixed by private bootstrap; cross-origin and unpinned requests rejected, cookies/tokens stripped; V4 snapshot.")

# Launch report and failed restart rollback are local, bounded and do not expose credentials.
report_names={"_write_launch_report","_report_update","_report_stage","_report_proxy"}
report_nodes=[node for node in ast.parse(start_text).body if isinstance(node,ast.FunctionDef) and node.name in report_names]
with tempfile.TemporaryDirectory() as td:
    path=Path(td)/"launch-report.json"
    ns={"ACE_REPORT_LOCK":threading.RLock(),"ACE_REPORT_PATH":path,
        "ACE_REPORT":{"schema":1,"stages":[],"proxy":{}},"json":json}
    exec(compile(ast.Module(body=report_nodes,type_ignores=[]),"<launch-report>","exec"),ns)
    ns["_report_update"]("gpu",{"name":"synthetic T4","cap":"7.5"})
    for i in range(90): ns["_report_stage"]("setup",float(i),0)
    ns["_report_proxy"](mode="private_gateway",browser_bootstrap=True,browser_relay_html_200=True)
    data=json.loads(path.read_text())
    assert len(data["stages"])==80 and data["stages"][0]["seconds"]==10
    assert data["proxy"]["browser_relay_html_200"] is True
    assert "http" not in path.read_text().lower()
    assert "token" not in path.read_text().lower()
# Check actual idle predicate, including malformed/incomplete status.
idle=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="_ace_idle_for_proxy_restart")
state={"readiness":"ready","busy":False,"current":None,"running":[],"queued":[]}
idle_ns={"_ace_api":lambda path:state}
exec(compile(ast.Module(body=[idle],type_ignores=[]),"<idle>", "exec"),idle_ns)
assert idle_ns["_ace_idle_for_proxy_restart"]() is True
for key,value in (("readiness","loading"),("busy",True),("current","song"),("running",["song"]),("queued",["song"])):
    copy=state.copy();copy[key]=value
    idle_ns["_ace_api"]=lambda path,copy=copy:copy
    assert idle_ns["_ace_idle_for_proxy_restart"]() is False
idle_ns["_ace_api"]=lambda path:{}
assert idle_ns["_ace_idle_for_proxy_restart"]() is False
print("OK: rollback after failed restart, 80-stage bounded launch report, seven idle predicate cases.")

import io
decode=gateway_ns["_read_gateway_chunks"]
spool,length=decode(io.BytesIO(b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n"),10)
assert length==5 and spool.read()==b"abcde"
spool.close()
for data,limit,typ in [(b"ZZ\r\n",10,ValueError),(b"3\r\na",10,ValueError),
                       (b"0\r\nX-Test: value\r\n\r\n",10,ValueError),
                       (b"B\r\n",10,OverflowError)]:
    try:
        decode(io.BytesIO(data),limit)
    except typ:
        pass
    else:
        raise AssertionError("Invalid/oversized chunks must fail")
print("OK: actual HTTP chunked uploads, strict ambiguity rejection, truncated and oversized bodies.")

print("OK: documented upload headers forwarded, Range/206 seek, HEAD and unavailable backend 502.")

# Generator-first order and deferred addon registration when the service is busy.
assert start_text.index("PANEL_SHOWN=True") < start_text.index('sheet_runtime=install_sheet_runtime(profile)',start_text.index("PANEL_SHOWN=True"))
assert 'sheet_runtime=None if GENERATOR_FIRST else install_sheet_runtime(profile,weights_verified=' in start_text
assert "PROBE_SHEETSAGE2_CUDA = False" in start_text
assert 'raise RuntimeError("ACE jest zajęte; nie zatrzymuję usługi ani nie uruchamiam drugiej kopii.")' in start_text
register=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="register_sheet_when_idle")
register_ns={"ours":lambda:True,"_ace_idle_for_proxy_restart":lambda:False,
             "time":SimpleNamespace(monotonic=lambda:1,sleep=lambda x:None),
             "logged":lambda *a,**k:(_ for _ in ()).throw(AssertionError("Must not register busy service"))}
exec(compile(ast.Module(body=[register],type_ignores=[]),"<defer-addon>","exec"),register_ns)
assert register_ns["register_sheet_when_idle"](Path("/local-sheet"),wait_seconds=0) is False
print("OK: generator-first SheetSage sequencing, busy registration defer, marker hash and legacy marker migration.")


# Mount failure must not block START or write into a fake Drive directory.
import sys
import os
from unittest.mock import patch
names={"_drive_available","_connect_drive","_storage_paths","_report_storage"}
nodes=[n for n in start_tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
with tempfile.TemporaryDirectory() as td:
    mount=Path(td)/"drive"
    local=Path(td)/"local"
    (mount/"MyDrive").mkdir(parents=True)
    calls=[]
    mounted=[False]
    def fail_mount(*args,**kwargs):
        calls.append(kwargs)
        raise ValueError("mount failed")
    fake_drive=SimpleNamespace(mount=fail_mount)
    fake_os=SimpleNamespace(path=SimpleNamespace(ismount=lambda p:mounted[0]))
    reports={}
    ns={"Path":Path,"os":fake_os,"tempfile":tempfile,"_report_update":lambda k,v:reports.update({k:v})}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<drive-recovery>","exec"),ns)
    connect=ns["_connect_drive"]; storage=ns["_storage_paths"]
    with patch.dict(sys.modules,{"google":SimpleNamespace(colab=SimpleNamespace(drive=fake_drive)),
                                 "google.colab":SimpleNamespace(drive=fake_drive)}):
        assert connect(True,"local",45,mount)==(None,"disabled") and not calls
        assert connect(False,"auto",45,mount)==(None,"disabled") and not calls
        shared,status=connect(True,"auto",45,mount)
        assert shared is None and status=="fallback" and len(calls)==1
        assert calls[0]=={"force_remount":False,"timeout_ms":45000}
        assert not (mount/"MyDrive"/"ACE-Flash").exists()
        paths=storage(local,shared,True,True,True,"auto")
        assert paths=={"models":local/"models","outputs":local/"songs","cache":None}
        ns["_report_storage"](status,paths,shared)
        assert reports["storage"]=={"drive":"fallback","models_persistent":False,"outputs_persistent":False,"cache_persistent":False}
        try:
            connect(True,"required",45,mount)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Required Drive must not silently fall back")
        fake_drive.mount=lambda *a,**kw:None
        assert connect(True,"auto",45,mount)==(None,"fallback")
        mounted[0]=True
        shared,status=connect(True,"auto",45,mount)
        assert shared==mount/"MyDrive"/"ACE-Flash" and status=="mounted"
        paths=storage(local,shared,True,False,True,"auto")
        assert paths=={"models":shared/"models","outputs":local/"songs","cache":shared/"compiled-cache"}
        assert not list(shared.rglob(".ace-write-test-*"))
        with patch.object(tempfile,"NamedTemporaryFile",side_effect=OSError("read-only")):
            assert storage(local,shared,True,True,True,"auto")=={"models":local/"models","outputs":local/"songs","cache":None}
        mounted[0]=False
        assert storage(local,shared,True,True,True,"auto")["cache"] is None
        # Reproduce the exact frontend exception from google.colab._message.
        class ColabError(Exception): pass
        class MessageError(ColabError): pass
        auth_calls=[]
        def credential_failure(*a,**kw):
            auth_calls.append(1)
            raise MessageError("Error: credential propagation was unsuccessful")
        fake_drive.mount=credential_failure
        assert connect(True,"auto",45,mount)==(None,"fallback_credentials")
        assert connect(True,"auto",45,mount)==(None,"fallback_cached_auth")
        assert len(auth_calls)==1
        assert connect(True,"auto",45,mount,retry=True)==(None,"fallback_credentials")
        assert len(auth_calls)==2
        try:
            connect(True,"required",45,mount)
        except RuntimeError as err:
            assert isinstance(err.__cause__,MessageError)
        else:
            raise AssertionError("Required mode must surface credentials failure")
        mounted[0]=True
        assert connect(True,"auto",45,mount)[1]=="mounted"
        mounted[0]=False
        fake_drive.mount=lambda *a,**kw:(_ for _ in ()).throw(KeyboardInterrupt())
        try:
            connect(True,"auto",45,mount)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("User cancellation must propagate")
assert start_text.count("drive.mount(")==1
assert start_text.index("_show_ace()",start_text.index('print("ACE już działa w tej sesji.')) < start_text.index("shared,drive_status=_connect_drive",start_text.index('print("ACE już działa w tej sesji.'))
assert 'gateway_ready=True,browser_bootstrap=False' in start_text
print("OK: Drive mount failure, fake mount rejection, local/required modes, write permission failure, disconnect, cancellation, live panel first and gateway status.")

# Stability-first T4 and complete-ready default; explicit restart is idle-gated.
assert "RESTART_SAFE_PROFILE = False" in start_text
assert "GENERATOR_FIRST = False" in start_text and "SHOW_INLINE_PANEL = False" in start_text
assert 'ENV.update(ACEMUSIC_PINNED_RAM_GIB="0",ACEMUSIC_PIN_ENCODERS="0")' in start_text
assert 'ENV["ACEMUSIC_AUDIO_IPC"]="fused"' in start_text
assert 'if (RESTART_SAFE_PROFILE or RESTART_SELECTED_PROFILE) and _ace_identity():\n    if not _ace_idle_for_proxy_restart():' in start_text
assert start_text.index("sheet_registered=register_sheet_when_idle(sheet_runtime) if sheet_runtime else False") < start_text.index("if not PANEL_SHOWN:",start_text.index("sheet_registered=register_sheet_when_idle(sheet_runtime) if sheet_runtime else False"))
assert "ace_diagnostics(show_logs=True)" in start_text

# Source gate: no patch on unknown release or missing exact anchors.
with tempfile.TemporaryDirectory() as td:
    source=Path(td); web=source/"src"/"web"; web.mkdir(parents=True)
    (web/"app.js").write_text("different release")
    assert gateway_ns["_studio_patches"](source,"v0.4.2")=={}
    assert gateway_ns["_studio_patches"](source,"v9.9.9")=={}
print("OK: byte-matched asset relay, no-cache headers, unknown-source passthrough, stable T4 and SheetSage readiness order.")

# Exercise positive and negative patch construction from the precise release anchors.
patch_fn=next(n for n in gateway_defs if n.name=="_studio_patches")
spec_node=next(n for n in patch_fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="specs" for t in n.targets))
specs=ast.literal_eval(spec_node.value)
with tempfile.TemporaryDirectory() as td:
    source=Path(td); web=source/"src"/"web"; web.mkdir(parents=True)
    for name,pairs in specs.items():
        (web/name).write_text("\n".join(before for before,_ in pairs))
    assets=gateway_ns["_studio_patches"](source,"v0.4.2")
    assert set(assets)=={"/"+name for name in specs}
    for name,pairs in specs.items():
        old,new=assets["/"+name]
        assert old==(web/name).read_bytes() and old!=new
        assert all(after.encode() in new for _,after in pairs)
    (web/"visuals-tab.js").write_text("unknown source")
    assert set(gateway_ns["_studio_patches"](source,"v0.4.2"))=={"/"+name for name in specs if name!="visuals-tab.js"}
    assert gateway_ns["_studio_patches"](source,"v0.4.3")=={}
print("OK: positive exact release anchors, incompatible asset isolated and newer release left untouched.")


# Performance behavior, without GPU or external network.
batch_opts=gateway_ns["_batch_download_options"]
assert batch_opts("v0.4.2",True,True,True,False)==["--audio-encoder","--sheetsage2"]
assert batch_opts("v0.4.2",True,True,True,True)==["--audio-encoder"]
assert batch_opts("v0.4.2",False,True,True,False)==[]
assert batch_opts("v0.4.3",True,True,True,False)==[]
assert batch_opts("v0.4.2",True,False,True,False)==["--sheetsage2"]
assert batch_opts("v0.4.2",True,False,False,False)==[]
progress=gateway_ns["_is_model_progress"]
assert progress(" 88.7%  3.22 / 3.63 GiB  110.8 MiB/s checking lm/model.safetensors")
assert progress("\x1b[K 0.0%  0.00 / 1.81 GiB 0.0 MiB/s")
assert not progress("ERROR 99.0% failed") and not progress("Waiting for model loading")
timeout=gateway_ns["_gateway_timeout"]
assert timeout("GET","/api/sessions/"+"c"*32+"/events")==20
assert timeout("GET","/api/info")==20 and timeout("POST","/api/info")==600
assert timeout("GET","/api/audio/long-generation")==600
reuse=gateway_ns["_gateway_reusable"]
server=SimpleNamespace(fileno=lambda:7)
meta={"server":server,"target_port":12345,"signature":"patch","state":{"root_url":"https://synthetic.colab.dev/"},"probe":"/nonce"}
assert reuse(server,meta,12345,"patch")
assert not reuse(server,meta,12346,"patch") and not reuse(server,meta,12345,"new")
server.fileno=lambda:-1
assert not reuse(server,meta,12345,"patch")
assert "Cache kompilacji bez zmian" in start_text
assert "download-batch-" in start_text and "download-plan-" not in start_text
print("OK: combined model verification option, no false reuse after failed batch, bounded status polls, progress log classifier and same-session gateway reuse.")

# Test the actual prepare function: failed optional batch never marks extras ready.
prepare_fn=next(n for n in ast.walk(start_tree) if isinstance(n,ast.FunctionDef) and n.name=="prepare")
calls=[]
fail_batch=[False]
def fake_logged(args,name,env,check=True):
    calls.append((list(args),name,check))
    return 1 if fail_batch[0] and name.startswith("download-batch-") else 0
prepare_ns={"ace_args":lambda action,p:[action,p["name"]],"logged":fake_logged,"ENV":{},
            "_batch_download_options":batch_opts,"tag":"v0.4.2","BATCH_MODEL_DOWNLOADS":True,
            "INSTALL_AUDIO_ENCODER":True,"INSTALL_SHEETSAGE2":True,"GENERATOR_FIRST":False}
exec(compile(ast.Module(body=[prepare_fn],type_ignores=[]),"<batch-prepare>","exec"),prepare_ns)
assert prepare_ns["prepare"]({"name":"fixture"})==frozenset(["--audio-encoder","--sheetsage2"])
assert [name for _,name,_ in calls]==["setup-fixture","download-batch-fixture"]
calls.clear();fail_batch[0]=True
assert prepare_ns["prepare"]({"name":"fixture"})==frozenset()
assert [name for _,name,_ in calls]==["setup-fixture","download-batch-fixture","download-fixture"]
# Fingerprinting is only a skip-copy decision, not a replacement for upstream validation.
cache_defs=[n for n in ast.walk(start_tree) if isinstance(n,ast.FunctionDef) and n.name in ("cache_fingerprint","cache_stamp")]
cache_ns={"hashlib":__import__("hashlib"),"json":json}
exec(compile(ast.Module(body=cache_defs,type_ignores=[]),"<cache-fingerprint>","exec"),cache_ns)
with tempfile.TemporaryDirectory() as td:
    root=Path(td); (root/"vllm").mkdir()
    file=root/"vllm"/"fixture"; file.write_bytes(b"cache")
    tar=root/"private.tar";tar.write_bytes(b"archive")
    first=cache_ns["cache_stamp"](tar,root)
    assert first==cache_ns["cache_stamp"](tar,root)
    file.write_bytes(b"new-cache");assert first!=cache_ns["cache_stamp"](tar,root)
print("OK: actual optional batch success and fallback, cache stamp change detection.")


# Dual-device gateway slots preserve independent Host pins and live tabs.
from types import SimpleNamespace
names={"_remote_slot","_gateway_reusable","_show_private_gateway"}
nodes=[n for n in start_tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
opened=[]
class FakeServer:
    def __init__(self):
        self.server_port=25000+len(opened)
        self.closed=False
        opened.append(self)
    def fileno(self): return -1 if self.closed else 8
    def shutdown(self): self.closed=True
    def server_close(self): self.closed=True
def make_gateway(port,reporter=None,studio_assets=None):
    server=FakeServer()
    return server,{"host":None,"origin":None,"root_url":None,"verified":False},"/unique-"+str(server.server_port)
fail=[False]
overrides={}
def provider(port):
    if fail[0]:return None,None
    host=overrides.get(port,f"session-{port}.colab.googleusercontent.com")
    return "https://"+host+"/",host
ns={"USE_PRIVATE_GATEWAY":True,"ALLOW_REMOTE":True,"REMOTE_DEVICE_SLOT":"primary","PORT":23765,
    "PATCH_STUDIO_UI":False,"SHOW_INLINE_PANEL":False,"Path":Path,"json":json,"urlsplit":urlsplit,"urlunsplit":urlunsplit,
    "html":__import__("html"),"display":lambda *a:None,"HTML":lambda x:x,
    "_make_private_gateway":make_gateway,"_get_colab_proxy":provider,"_report_proxy":lambda **k:None}
exec(compile(ast.Module(body=nodes,type_ignores=[]),"<two-device-gateway>","exec"),ns)
select=ns["_remote_slot"]
assert select(True,"secondary",True)=="secondary" and select(False,"primary",True)=="primary"
for args in ((False,"secondary",True),(True,"primary",False),(True,"other",True)):
    try:select(*args)
    except ValueError:pass
    else:raise AssertionError("Invalid remote slot accepted")
show=ns["_show_private_gateway"]
assert show()
primary=ns["ACE_GATEWAY_SLOTS"]["primary"]["server"]
ns["REMOTE_DEVICE_SLOT"]="secondary"
assert show()
secondary=ns["ACE_GATEWAY_SLOTS"]["secondary"]["server"]
assert primary is not secondary and not primary.closed and not secondary.closed
assert show() and ns["ACE_GATEWAY_SLOTS"]["secondary"]["server"] is secondary
# Changed provider mapping replaces only selected slot.
overrides[secondary.server_port]="changed.colab.dev"
assert show()
assert secondary.closed and not primary.closed
second2=ns["ACE_GATEWAY_SLOTS"]["secondary"]["server"]
# No private link on a failed reconnect: previous verified slot persists.
fail[0]=True
assert not show() and not second2.closed and not primary.closed
fail[0]=False
ns["ALLOW_REMOTE"]=False;ns["REMOTE_DEVICE_SLOT"]="primary"
assert show()
assert second2.closed and not primary.closed and set(ns["ACE_GATEWAY_SLOTS"])=={"primary"}
# Verify secondary START branch cannot start a second worker or mount Drive.
branch=next(n for n in start_tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=="SECONDARY_ONLY" and n.orelse)
calls={n.func.id for b in branch.body for n in ast.walk(b) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
assert "_show_ace" in calls and not ({"prepare","_connect_drive","start","stop_ace"} & calls)
print("OK: 2 private gateway slots, no second installation, independent reconnect, no lost first gateway, opt-out closure.")


# Actual JS helper behavioral tests in Node, no browser/GPU or private content.
import subprocess
js_status=specs["app.js"][0][1]
code=js_status[js_status.index("let aceTiming="):js_status.index("async function aceHealthCheck")]
filepatch=next(after for before,after in specs["app.js"] if "function aceLocalFileKind" in after)
filejs=filepatch[:filepatch.index("function aceRouteFile")]
pcmpatch=next(after for before,after in specs["app.js"] if "const acePCMCache" in after)
pcmjs=pcmpatch[:pcmpatch.index("async function readPcm")]
js=r"""
const assert=require("node:assert/strict");const navigator={deviceMemory:8};
"""+code+filejs+pcmjs+r"""
aceObserve(1,"running",{stage:"music",current:10,total:100},0);
aceObserve(1,"running",{stage:"music",current:20,total:100},2500);
const p={stage:"music",current:40,total:100};
const t=aceObserve(1,"running",p,5000);
assert.equal(aceETA(t,p,5000),10);
assert.equal(aceETA(t,p,27000),null);
assert.equal(aceETA(aceObserve(1,"running",{stage:"first_window",current:768,total:768},6000),{current:768,total:768},6000),null);
assert.equal(aceTiming.samples.length,1);
for(const [time,end] of [[0,480000],[5000,960000],[10000,1440000]])aceObserveAudio(2,{event:"audio",end},false,time);
assert.equal(aceAudioETA(2,60,10000),15);
assert.equal(aceAudioETA(3,60,10000),null);
assert.equal(aceAudioETA(2,60,140001),null);
assert.equal(aceLocalFileKind({name:"song.MP3",type:"application/octet-stream"}),"audio");
assert.equal(aceLocalFileKind({name:"inputs.json",type:"application/json"}),"json");
assert.equal(aceLocalFileKind({name:"fake.exe",type:"application/octet-stream"}),"");
const version={id:"test",status:"complete",samples:192000};
const key=acePCMKey(version,0,2,"track");
const buf=new Float32Array([1,2,3,4]).buffer;
acePCMPut(key,version.id,buf,32);
let read=acePCMGet(key);read[0]=99;
assert.equal(acePCMGet(key)[0],1);
assert.equal(acePCMKey({...version,status:"running"},0,2,"track"),null);
aceDropPCM("test");assert.equal(acePCMGet(key),null);
acePCMPut("a","a",buf,16);acePCMPut("b","b",buf,16);
assert.equal(acePCMGet("a"),null);assert.equal(acePCMGet("b")[0],1);
"""
subprocess.run(["node","-e",js],check=True)
print("OK: live telemetry host boundary, ETA with stage reset and stale data, audio upload routing, bounded PCM cache copies and eviction.")

edit_nb=json.loads((Path(__file__).resolve().parents[1]/'ACE_Audio_Extend.ipynb').read_text())
for cell in edit_nb['cells']:
    if cell['cell_type']=='code': ast.parse(''.join(cell['source']))
print('OK: independent local audio editing notebook parses.')


# Real private HTTP direct preview on synthetic bytes (not a generated song).
import struct
uid="a"*32
other="b"*32
class FakeUpload(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        ident=self.path.rsplit("/",1)[-1]
        data=json.dumps({"id":ident,"status":"complete","options":{"upload":"synthetic.wav"} if ident==uid else {}}).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers();self.wfile.write(data)
with tempfile.TemporaryDirectory() as td:
    raw=Path(td); (raw/uid).mkdir(); (raw/other).mkdir()
    source=bytes([0])*384+bytes([1])*384+bytes([2])*384
    (raw/uid/"audio.f32").write_bytes(source); (raw/other/"audio.f32").write_bytes(source)
    gateway_ns["OUT"]=raw
    backend=ThreadingHTTPServer(("127.0.0.1",0),FakeUpload)
    threading.Thread(target=backend.serve_forever,daemon=True).start()
    relay,state,probe=gateway_ns["_make_private_gateway"](backend.server_port)
    state["origin"]="https://dynamic.public.prod.r.colab.dev";state["root_url"]=state["origin"]+"/"
    base="/__ace_upload_audio/"+uid
    try:
        assert ask("GET",base+"/preview")[0]==403
        assert ask("GET",probe)[0]==303
        status,wav=ask("GET",base+"/preview")
        assert status==200 and wav[:4]==b"RIFF" and wav[8:12]==b"WAVE"
        assert struct.unpack_from("<I",wav,4)[0]==len(wav)-8
        assert wav[56:]==source
        assert ask("GET",base+"/preview",headers={"Range":"bytes=50-65"})==(206,wav[50:66])
        assert response_headers["Content-Range"]==f"bytes 50-65/{len(wav)}"
        assert ask("GET",base+"/preview",headers={"Range":"bytes=-8"})==(206,wav[-8:])
        assert ask("GET",base+"/preview",headers={"Range":"bytes=999999-"})[0]==416
        assert ask("HEAD",base+"/preview")== (200,b"")
        status,extended=ask("GET",base+"/extended?start_ms=1&end_ms=2&repeats=2")
        assert status==200 and extended[56:]==source[:768]+source[384:768]*2+source[768:]
        assert response_headers["Content-Disposition"]=='attachment; filename="ACE-extended.wav"'
        assert ask("GET",base+"/extended?start_ms=1&end_ms=9&repeats=2")[0]==400
        assert ask("GET",base+"/extended?start_ms=1&end_ms=2&repeats=17")[0]==400
        assert ask("GET","/__ace_upload_audio/"+other+"/preview")[0]==404
        assert ask("GET",base+"/preview",headers={"Sec-Fetch-Site":"cross-site"})[0]==403
        assert ask("GET",base+"/preview",host="other.relay.internal")[0]==403
        assert ask("GET",base+"/preview",headers={"Origin":"https://elsewhere.test"})[0]==403
        (raw/uid/"audio.f32").unlink();(raw/uid/"audio.f32").symlink_to(raw/other/"audio.f32")
        assert ask("GET",base+"/preview")[0]==404
    finally:
        relay.shutdown();relay.server_close();backend.shutdown();backend.server_close()
        gateway_ns.pop("OUT")
print("OK: authenticated upload-only WAV streaming, byte ranges including header, exact repeated source frames, invalid edits and symlink refusal.")


# GPU-first policy: resident audio and staged LM, without the low-VRAM
# worker's forced pinned copies. No CUDA allocations in this test.
assert fast(g(14*1024,"7.5"),"fast-auto")["name"]=="gpu-first-int4"
assert fast(g(13*1024,"8.6"),"fast-auto")["name"]=="gpu-first-int4"
assert fast(g(13*1024-1,"7.5"),"fast-auto")["name"]=="safe-int4"
assert fast(g(15*1024,"7.0"),"fast-auto")["name"]=="safe-int4"
assert fast(g(20*1024,"8.9"),"fast-auto")["name"]=="fast-int4"
for card in [g(12*1024,"7.5"),g(15*1024,"7.0"),g(15*1024,"unknown")]:
    try:fast(card,"gpu-first-int4")
    except ValueError:pass
    else:raise AssertionError("GPU-first must reject insufficient/unsupported GPU")
apply_fn=next(n for n in ast.walk(start_tree) if isinstance(n,ast.FunctionDef) and n.name=="apply_profile")
env={"ACEMUSIC_LOW_VRAM":"1","ACEMUSIC_SPLIT_VOCAB":"1","ACEMUSIC_AUDIO_VRAM_GIB":"4"}
class FakeDisk:
    @staticmethod
    def disk_usage(path):return SimpleNamespace(free=16*1024*1024)
ns={"ENV":env,"shutil":FakeDisk,"COMPILE_MODE":"upstream-auto"}
exec(compile(ast.Module(body=[apply_fn],type_ignores=[]),"<profile-env>","exec"),ns)
ns["apply_profile"](fast(g(15000,"7.5"),"gpu-first-int4"))
assert env["ACEMUSIC_LOW_VRAM"]=="0" and env["ACEMUSIC_PARK_ENCODERS"]=="1"
assert env["ACEMUSIC_PIN_ENCODERS"]=="0" and env["ACEMUSIC_PINNED_RAM_GIB"]=="0"
assert env["ACEMUSIC_SPLIT_VOCAB"]=="0" and env["ACEMUSIC_DECODER_HALF"]=="1"
assert env["ACEMUSIC_VLLM_DTYPE"]=="float16" and env["ACEMUSIC_COMPILE"]=="0"
assert "ACEMUSIC_AUDIO_VRAM_GIB" not in env and env["ACEMUSIC_AUDIO_IPC"]=="fused"
ns["apply_profile"](fast(g(15000,"7.5"),"safe-int4"))
assert env["ACEMUSIC_LOW_VRAM"]=="1" and env["ACEMUSIC_SPLIT_VOCAB"]=="1" and "ACEMUSIC_PARK_ENCODERS" not in env
with tempfile.TemporaryDirectory() as td:
    source=Path(td); p=source/"acemusic/backend/pytorch";p.mkdir(parents=True)
    (p/"dit.py").write_text("ACEMUSIC_PARK_ENCODERS ACEMUSIC_PIN_ENCODERS")
    (p/"worker.py").write_text("ACEMUSIC_LOW_VRAM take_turns(dit, decoder, device)")
    assert gateway_ns["_gpu_first_supported"](source,"v0.4.2")
    assert not gateway_ns["_gpu_first_supported"](source,"v0.4.3")
    (p/"dit.py").unlink()
    assert not gateway_ns["_gpu_first_supported"](source,"v0.4.2")
stats=gateway_ns["_ace_ram_breakdown"]()
assert isinstance(stats,dict) and all(type(v) is int and v>=0 for v in stats.values())
assert "RESTART_SELECTED_PROFILE = False" in start_text
assert 'if SECONDARY_ONLY and (RESTART_SAFE_PROFILE or RESTART_SELECTED_PROFILE):' in start_text
print("OK: GPU-first staged resident flags, threshold and architecture limits, safe fallback environment, exact upstream gate, RAM diagnostics.")

# Rhythm-aware visualizer behavior using the real patched functions and synthetic accents.
ball_anchor = specs["visuals-data.js"][0][1]
ball_js = 'function ballHits({notes, strength, perSecond, beat, phase, drift, duration, melody}) {\n' + ball_anchor
# Isolate core timing selection for Node tests; use exact patched fragment.
ball_js += 'return kept.map(({time,pitch})=>({time,pitch}));\n}'
editing = specs["visuals-edit.js"][0][1].replace("export function ", "function ")
camera = specs["visuals-edit.js"][1][1]
rhythm_js = r"""
const assert=require("node:assert/strict");
const driftAt=()=>0, clamp=(x,l,h)=>Math.max(l,Math.min(h,x)), SHORTEST=.4,
groupOf={ball:"real",rhythm:"music",fflow:"flash"}, ENDING={id:"fneon"}, newId=()=>"test";
""" + ball_js + editing + r"""
function cameraCuts(song,clip,start,end,short=true) {
const shotLength=Math.max(short?6:11,song.beat*(short?8:16)),cuts=[];
""" + camera + r"""
return cuts;
}
const strength=new Float32Array(1500);
for(const [f,v] of [[151,.4],[154,.9],[318,.82],[505,.74]])strength[f]=v;
const song={perSecond:50,beat:.5,phase:.1,duration:30,drift:[],strength,
notes:[{time:3.01,pitch:55}],sections:[0,8,16,24],melody:new Float32Array(60)};
const hits=ballHits(song);
assert(hits.some(h=>Math.abs(h.time-3.08)<.02));
assert(!hits.some(h=>Math.abs(h.time-3.02)<.02));
assert(hits.some(h=>Math.abs(h.time-6.36)<.02));
assert(hits.every((h,i)=>!i||h.time>hits[i-1].time));
assert(ballHits({...song,duration:.08,strength:new Float32Array(4),notes:null}).length>0);
const picks=["ball","rhythm"], clips=planClips(song,picks,{from:0,to:30});
assert(clips.length>song.sections.length);
assert.deepEqual(new Set(clips.map(c=>c.theme)), new Set(picks));
assert(clips.every((c,i)=>!i||c.time>clips[i-1].time));
const c=cameraCuts(song,{theme:"ball",shot:2,hard:true},0,14.4);
assert.equal(c[0].hard,true);assert.equal(c[0].shot,2);
assert.equal(c.at(-1).end,14.4);
assert(c.every((cut,i)=>!i||cut.time===c[i-1].end));
const ending=planClips({...song,duration:60,sections:[0,20,40,58]},["fflow"],{from:0,to:60});
assert.equal(ending.at(-1).theme,"fneon");
assert(ending.every((x,i)=>!i||x.time>ending[i-1].time));
"""
subprocess.run(["node","-e",rhythm_js],check=True)
print("OK: strongest actual onsets win, written notes do not mask attacks, silent/short audio fallback, diverse clips and continuous camera cuts.")
