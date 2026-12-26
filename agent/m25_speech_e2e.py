import asyncio,json,time,base64,subprocess,urllib.request,wave,sys,math,struct,websockets
P=sys.argv[1]; OUT=sys.argv[2]
LINES=[("en","Shall we meet near Euljiro at three thirty, or is that too early for you?"),("ko","네, 좋아요. 오후 3시 30분에 을지로 3가역 5번 출구에서 만나요."),("en","The total is 12,500 won, about 9.3 dollars. Dr. Kim said it's fine."),("ja","はい、わかりました。明日の午後三時に会いましょう。"),("en","Okay.")]
def worker():
    r=subprocess.run(["pgrep","-f","core.components.tts.worker_proc"],capture_output=True,text=True).stdout.split(); return r
async def main():
    async with websockets.connect(f'ws://localhost:{P}/api/v1/ws',max_size=None) as ws:
        async def rx(t=15): return json.loads(await asyncio.wait_for(ws.recv(),t))
        async def utter(uid,timeout=15):
            t0=time.monotonic(); first=None; got=[]; 
            while True:
                m=await rx(timeout)
                if m.get('utteranceId')!=uid: continue
                if first is None: first=(time.monotonic()-t0)*1e3
                if m['type']=='speech_failed': return first,got,m['reason']
                got.append(m)
                if m['last']: return first,got,None
        speak=lambda uid,text,lang: ws.send(json.dumps(dict(type='speak',utteranceId=uid,text=text,language=lang,rate=1.15)))
        await ws.send(json.dumps(dict(type='start',lang='ko',targetLang='en')))
        m={}
        while m.get('type')!='ready': m=await rx()
        print('ready.speech',m['speech'])
        for i,(l,t) in enumerate(LINES):
            await speak(f'a{i}',t,l); first,got,err=await utter(f'a{i}')
            pcm=b''.join(base64.b64decode(g['audio']) for g in got); sec=len(pcm)/2/24000
            print(l,'first %.0f ms'%first,'clauses',len(got),'audio %.1fs'%sec,'seq ok',[g['seq'] for g in got]==list(range(len(got))),'text rejoins',''.join(g['text'] for g in got)==t,'err',err)
            with wave.open(f'{OUT}/tts_{i}_{l}.wav','wb') as w: w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(pcm)
        await speak('u','Hallo','xx'); print('unknown language ->',(await utter('u'))[2])
        await speak('e','...','en'); print('no words ->',(await utter('e'))[2])
        await speak('s',LINES[0][1]*3,'en'); await asyncio.sleep(.05); await ws.send('{"type":"stop_speaking"}'); await speak('s2','After stop.','en')
        seen=[]
        while True:
            m=await rx()
            if m['type'] in('speech','speech_failed'): seen.append((m['utteranceId'],m.get('reason') or m['seq']))
            if m.get('utteranceId')=='s2' and (m.get('last') or m['type']=='speech_failed'): break
        print('after stop saw',seen)
        mine=[p for p in worker() if open(f'/proc/{p}/environ','rb').read().find(b'STITY_SERVER__PORT='+P.encode())>=0]
        print('voice process',len(mine)); await speak('k',LINES[0][1]*3,'en'); await asyncio.sleep(.1); subprocess.run(['kill','-9',*mine])
        t=time.monotonic(); print('killed mid-line ->',(await utter('k'))[2],'in %.0f ms'%((time.monotonic()-t)*1e3))
        await speak('k2','Hi.','en'); print('while down ->',(await utter('k2'))[2])
        while True:
            await asyncio.sleep(1); await speak('k3','I am back.','en'); r=await utter('k3')
            if r[2] is None: print('voice back after %.1f s'%(time.monotonic()-t)); break
            if time.monotonic()-t>60: print('NOT BACK',r[2]); break
        q=lambda amp:b''.join(struct.pack('<h',int(amp*max(0,math.sin(i*2*math.pi*4/16000))*math.sin(i*.07))) for i in range(16000))
        for amp in (10000,350,10000):
            pcm=q(amp)
            for _ in range(9):
                for k in range(0,32000,6400): await ws.send(pcm[k:k+6400]); await asyncio.sleep(.03)
        hints=[]
        try:
            while True:
                m=await rx(1.5)
                if m['type']=='audio_hint': hints.append(m['hint'])
        except asyncio.TimeoutError: pass
        print('hints normal->quiet->normal:',hints)
    t=urllib.request.urlopen(f'http://localhost:{P}/api/v1/metrics').read().decode()
    print('\n'.join(l for l in t.splitlines() if ('speech' in l or 'tts' in l) and l[0]!='#' and 'bucket' not in l))
asyncio.run(asyncio.wait_for(main(),110))
