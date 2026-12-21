"""Read-only detail view for the native controller, on demand and loopback only."""
import threading,time
import start

def page():
    html=start.html_template()
    # Reuse chart and review renderer. Remove the entire browser capture controller.
    html=html[:html.index('function controls()')]
    html=html.replace('__NONCE__',start.token).replace('本机识别 · 只读','原生小窗 · 只读')
    html=html.replace("stream?'正在共享':'未共享'","'本机'").replace('共享','读取')
    html=html.replace('结算被识别后自动停止，最长 15 分钟。','结算后分局保存，等待新一局。关闭本页不会关闭小窗。')
    html=html.replace('<main>','<style>main>.toolbar,main>.settings,#tip,#feeFix{display:none!important}</style><main>')
    return (html+"""
let last='', nextTick;
const panelID='panel-'+crypto.randomUUID();
async function live(){
 clearTimeout(nextTick);
 try{
  const x=await post('live',null,panelID,!document.hidden&&document.hasFocus()?'focused':'away');
  const key=JSON.stringify(x);
  if(key!==last){
   last=key;show(x);
   if(x.journal?.id)saved(x.journal,x.mode==='done'?'已保存':'逐局记录');
   else set(el('logLine'),'逐局日志仅保存在本机 · 在小窗里调整设置');
  }
 }catch(e){
  last='';show({title:'小窗已断开',reason:'可从小窗重新打开详情。'});
 }
 clearTimeout(nextTick);
 nextTick=setTimeout(live,document.hidden?1800:350)
}
for(const ev of ['focus','blur','pageshow'])window.addEventListener(ev,live);
document.addEventListener('visibilitychange',live);
live();
</script></html>""").encode()

class Panel:
    def __init__(self,rounds,snapshot):
        start.log=rounds.log
        start.reader=True
        source=page()
        self.focus_owner=None
        self.focus_until=0.
        controller=self
        class ReadOnly(start.Handler):
            def do_GET(self):
                if self.headers.get('Host')!=start.HOST:return self.send({},status=403)
                if self.path!='/':return self.send({},status=404)
                self.send(source,'text/html')
            def do_POST(self):
                if self.path in ('/history','/review','/stock','/grid','/diagnostic','/benchmark'):return super().do_POST()
                if (self.path!='/live' or self.headers.get('Host')!=start.HOST or
                    self.headers.get('Origin')!=start.URL or self.headers.get('X-Viewer-Key')!=start.token):
                    return self.send({},status=403)
                owner=self.headers.get('X-Run','')
                if owner.startswith('panel-') and len(owner)<=50:
                    controller.focus(owner,self.headers.get('X-End')=='focused')
                self.send(snapshot())
        self.http=start.ThreadingHTTPServer(('127.0.0.1',0),ReadOnly)
        start.HOST='127.0.0.1:'+str(self.http.server_port)
        start.URL='http://'+start.HOST
        threading.Thread(target=self.http.serve_forever,daemon=True).start()
    def focus(self,owner,active):
        # Only signed same-origin /live polls from this instance. A
        # background review tab cannot cancel the focused tab's lease.
        if active:
            self.focus_owner=owner
            self.focus_until=time.monotonic()+1.3
        elif owner==self.focus_owner:
            self.focus_owner=None
            self.focus_until=0.
    def focused(self):
        return time.monotonic()<self.focus_until
    def show(self,logs=False):
        # Cover the browser activation gap before the initial poll.
        self.focus_until=time.monotonic()+2
        start.open_panel(logs=logs)
    def close(self):
        self.http.shutdown()
        self.http.server_close()

