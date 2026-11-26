// Hero card: a thick glass lens drifting over a radiograph. The lens is a
// signed-distance raymarched biconvex body shaded with refraction, dispersion
// and a softbox reflection; it magnifies the film, follows the pointer and
// throws a soft shadow. Without WebGL the card shows the plain film instead.
(function(){
  var $=function(id){return document.getElementById(id)};
  var reduce=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
  var XRAY='/static/hero-xray.jpg';
  function initGlass(){
    var host=$('glass'), canvas=$('glassCv');
    var opts={antialias:false,alpha:true,premultipliedAlpha:true};
    var gl=canvas.getContext('webgl2',opts)||canvas.getContext('webgl',opts);
    var xr=new Image();
    xr.onload=function(){
      host.style.backgroundImage='url('+XRAY+')';host.style.backgroundSize='cover';host.style.backgroundPosition='center';
      if(gl) start()};
    xr.src=XRAY;

    function start(){
      var FOV=45*Math.PI/180,CAM=5;

      /* studio softbox environment, so the rim has something to reflect */
      var ec=document.createElement('canvas');ec.width=1024;ec.height=512;var ex=ec.getContext('2d');
      ex.fillStyle='#1a1a1a';ex.fillRect(0,0,1024,512);
      function box(x,y,w,h,a){var g=ex.createLinearGradient(x,y,x,y+h);g.addColorStop(0,'rgba(255,255,255,'+a+')');g.addColorStop(1,'rgba(50,50,50,'+a*.2+')');
        ex.fillStyle=g;ex.shadowColor='#fff';ex.shadowBlur=80;ex.beginPath();if(ex.roundRect)ex.roundRect(x,y,w,h,60);else ex.rect(x,y,w,h);ex.fill()}
      box(50,100,300,312,1);box(674,100,300,312,1);box(350,-50,324,150,.9);ex.shadowBlur=0;

      var VS='attribute vec2 aPos;void main(){gl_Position=vec4(aPos,0.0,1.0);}';
      /* plate pass: the graded film, with the lens's soft shadow pressed into it */
      var PLATE_FS=[
'precision highp float;uniform sampler2D uPlate;uniform vec2 uRes;uniform vec3 uSh;',
'void main(){vec2 uv=gl_FragCoord.xy/uRes;vec3 c=texture2D(uPlate,uv).rgb;',
'  vec2 d=(uv-uSh.xy)*vec2(uRes.x/uRes.y,1.0);',
'  float sh=1.0-0.62*(1.0-smoothstep(uSh.z*0.5,uSh.z*1.7,length(d)));',
'  gl_FragColor=vec4(c*sh,1.0);}'
].join('\n');
      var GLASS_FS=[
'precision highp float;',
'uniform vec2 uRes;uniform float uAspect;uniform float uTanHalf;',
'uniform sampler2D uPlate;uniform sampler2D uEnv;',
'uniform mat3 uRot;uniform mat3 uRotT;uniform vec3 uCenter;uniform float uScale;uniform vec2 uCenterUv;',
'uniform float uDisp;uniform float uFrost;',
'const float PI=3.14159265359;const float CORE=2.2;const float IOR=1.5;const float THICKNESS=7.0;',
'const float RP=1.31;const float RR=0.22;const float A=1.0525;',   /* two faces of radius 1.45 centred +-A on z, rim rounded by RR: a thick biconvex lens */
'float map(vec3 p){float d1=length(p-vec3(0.0,0.0,-A))-RP;float d2=length(p-vec3(0.0,0.0,A))-RP;return max(d1,d2)-RR;}',
'vec3 mapNormal(vec3 p){const float e=0.004;vec2 k=vec2(1.0,-1.0);',
'  return normalize(k.xyy*map(p+k.xyy*e)+k.yyx*map(p+k.yyx*e)+k.yxy*map(p+k.yxy*e)+k.xxx*map(p+k.xxx*e));}',
'float rand(vec2 co){return fract(sin(dot(co.xy,vec2(12.9898,78.233)))*43758.5453);}',
'void main(){',
'  vec2 screenUv=gl_FragCoord.xy/uRes;vec2 ndc=screenUv*2.0-1.0;',
'  vec3 D=normalize(vec3(ndc.x*uTanHalf*uAspect,ndc.y*uTanHalf,-1.0));',
'  vec3 rd=normalize(uRotT*D);vec3 ro=(uRotT*-uCenter)/uScale;',
'  float bb=dot(ro,rd);float cc=dot(ro,ro)-1.3;float hh=bb*bb-cc;',
'  if(hh<0.0)discard;',
'  hh=sqrt(hh);float t=max(-bb-hh,0.0);float tMax=-bb+hh;bool hit=false;float md=1e9;float tb=t;',
'  for(int i=0;i<64;i++){if(t>tMax)break;float d=map(ro+rd*t);float rr=d/max(t,0.001);if(rr<md){md=rr;tb=t;}if(d<0.0008){hit=true;break;}t+=d*0.9;}',
'  float cover=1.0;',
'  if(!hit){float pxs=uTanHalf*2.0/uRes.y;cover=1.0-smoothstep(0.0,pxs*1.5,md);if(cover<=0.0)discard;t=tb;}',
'  vec3 pObj=ro+rd*t;vec3 nObj=mapNormal(pObj);',
'  vec3 vP=uCenter+uScale*(uRot*pObj);vec3 normal=normalize(uRot*nObj);vec3 viewDir=normalize(-vP);',
'  float ndv=max(dot(normal,viewDir),0.0);',
'  float fresnel=pow(1.0-ndv,3.0);',
'  vec2 lensOffset=(screenUv-uCenterUv)*(CORE*0.15)*pow(ndv,2.0);',   /* magnifies about the lens centre, fading toward the rim */
'  vec3 refractView=refract(-viewDir,normal,1.0/IOR);',
'  vec2 offset=refractView.xy*(THICKNESS*0.1)-lensOffset;',
'  vec3 reflectDir=reflect(-viewDir,normal);',
'  vec2 eq=vec2(atan(reflectDir.z,reflectDir.x)/(2.0*PI)+0.5,asin(clamp(reflectDir.y,-1.0,1.0))/PI+0.5);',
'  vec3 reflection=texture2D(uEnv,eq).rgb*1.5;',
'  vec3 transmission=vec3(0.0);',
'  vec2 uvR=screenUv+offset*(1.0+uDisp);vec2 uvG=screenUv+offset;vec2 uvB=screenUv+offset*(1.0-uDisp);',
'  float rnd=rand(screenUv)*6.2831853;float radius=0.0;float blurM=uFrost*0.025;',
'  for(int i=0;i<16;i++){float th=float(i)*2.39996323+rnd;radius+=1.0/16.0;vec2 bo=vec2(cos(th),sin(th))*radius*blurM;',
'    transmission.r+=texture2D(uPlate,clamp(uvR+bo,0.0,1.0)).r;transmission.g+=texture2D(uPlate,clamp(uvG+bo,0.0,1.0)).g;transmission.b+=texture2D(uPlate,clamp(uvB+bo,0.0,1.0)).b;}',
'  transmission/=16.0;',
'  float refl=0.02+0.85*fresnel;',
'  vec3 finalColor=mix(transmission,reflection,refl);',
'  vec3 L=normalize(vec3(-0.45,0.65,0.6));float lit=max(dot(normal,L),0.0);float rim=pow(1.0-ndv,2.0);',
'  finalColor+=rim*lit*0.8;',
'  finalColor*=1.0-rim*0.5*(1.0-lit);',
'  finalColor+=rim*(1.0-lit)*vec3(1.0,0.42,0.24)*0.7;',
'  gl_FragColor=vec4(finalColor,cover);}'
].join('\n');

      function compile(type,src){var sh=gl.createShader(type);gl.shaderSource(sh,src);gl.compileShader(sh);
        if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS)){console.warn(gl.getShaderInfoLog(sh));return null}return sh}
      function link(fs){var v=compile(gl.VERTEX_SHADER,VS),f=compile(gl.FRAGMENT_SHADER,fs);if(!v||!f)return null;
        var p=gl.createProgram();gl.attachShader(p,v);gl.attachShader(p,f);gl.linkProgram(p);
        return gl.getProgramParameter(p,gl.LINK_STATUS)?p:null}
      var pp=link(PLATE_FS),gp=link(GLASS_FS);
      if(!pp||!gp) return;
      var U=function(p,n){return gl.getUniformLocation(p,n)};
      var buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
      function tex(wrap){var t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,wrap);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);return t}
      var plateTex=tex(gl.CLAMP_TO_EDGE),envTex=tex(gl.REPEAT);
      gl.bindTexture(gl.TEXTURE_2D,envTex);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,0);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,ec);

      /* the plate: the film cover-fitted to the card and graded cool, blue glow above, cantaloupe below */
      var pc=document.createElement('canvas'),px=pc.getContext('2d',{willReadFrequently:true}),xw=xr.naturalWidth,xh=xr.naturalHeight,vw=1,vh=1;
      function buildPlate(){
        var kk=Math.min(1,1100/Math.max(vw,vh)),Wp=Math.max(2,Math.round(vw*kk)),Hp=Math.max(2,Math.round(vh*kk));
        pc.width=Wp;pc.height=Hp;
        var sc=Math.max(Wp/xw,Hp/xh),dw=xw*sc,dh=xh*sc;
        px.fillStyle='#02070a';px.fillRect(0,0,Wp,Hp);
        px.drawImage(xr,(Wp-dw)/2,(Hp-dh)/2,dw,dh);
        var d=px.getImageData(0,0,Wp,Hp),q=d.data;
        for(var j=0;j<q.length;j+=4){
          var l=(q[j]/255-.08)/.82;l=l<0?0:l>1?1:l;l=Math.pow(l,1.12);
          q[j]=2+l*212;q[j+1]=7+l*221;q[j+2]=10+l*234;q[j+3]=255}
        px.putImageData(d,0,0);
        px.globalCompositeOperation='screen';
        var g1=px.createRadialGradient(Wp*.5,-Hp*.08,0,Wp*.5,-Hp*.08,Hp*.7);g1.addColorStop(0,'rgba(2,151,222,.34)');g1.addColorStop(1,'rgba(2,151,222,0)');
        px.fillStyle=g1;px.fillRect(0,0,Wp,Hp);
        var g2=px.createRadialGradient(Wp*.5,Hp*1.1,0,Wp*.5,Hp*1.1,Hp*.68);g2.addColorStop(0,'rgba(252,115,77,.85)');g2.addColorStop(1,'rgba(252,115,77,0)');
        px.fillStyle=g2;px.fillRect(0,0,Wp,Hp);
        var g3=px.createRadialGradient(Wp*1.05,Hp*.3,0,Wp*1.05,Hp*.3,Hp*.45);g3.addColorStop(0,'rgba(252,115,77,.22)');g3.addColorStop(1,'rgba(252,115,77,0)');
        px.fillStyle=g3;px.fillRect(0,0,Wp,Hp);
        px.globalCompositeOperation='source-over';
        gl.bindTexture(gl.TEXTURE_2D,plateTex);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,1);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,pc)}

      function rot(yaw,pitch){var cy=Math.cos(yaw),sy=Math.sin(yaw),cx=Math.cos(pitch),sx=Math.sin(pitch);
        return new Float32Array([cy,0,-sy, sy*sx,cx,cy*sx, sy*cx,-sx,cy*cx])}
      function tr(m){return new Float32Array([m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]])}

      var nx=0,ny=0,hover=false,lx=0,ly=.05,tx=0,ty=0,visible=true,last=performance.now(),el=0,timer=0;
      function resize(){var d=Math.min(window.devicePixelRatio||1,2),r=host.getBoundingClientRect();
        vw=Math.max(2,Math.round(r.width*d));vh=Math.max(2,Math.round(r.height*d));canvas.width=vw;canvas.height=vh;buildPlate()}
      resize();
      if(window.ResizeObserver)new ResizeObserver(function(){clearTimeout(timer);timer=setTimeout(resize,80)}).observe(host);else addEventListener('resize',resize);
      host.addEventListener('pointermove',function(e){var r=host.getBoundingClientRect();hover=true;
        nx=((e.clientX-r.left)/Math.max(r.width,1))*2-1;ny=-(((e.clientY-r.top)/Math.max(r.height,1))*2-1)});
      host.addEventListener('pointerleave',function(){hover=false});
      if(window.IntersectionObserver)new IntersectionObserver(function(en){visible=en[0].isIntersecting}).observe(host);

      var halfFrame=CAM*Math.tan(FOV/2);
      function frame(now){
        requestAnimationFrame(frame);
        if(!visible||document.hidden) return;
        var dt=Math.min(.05,(now-last)/1000);last=now;el+=dt;
        var aspect=vw/vh;
        /* where the lens wants to be: a slow scan across the chest, or under the pointer */
        var wantX=hover?nx*.26:(reduce?0:Math.sin(el*.38)*.17);
        var wantY=hover?ny*.22+.04:(reduce?.05:.05+Math.sin(el*.26+1.3)*.11);
        var kp=1-Math.exp(-(hover?7:3)*dt);
        var ox=wantX-lx,oy=wantY-ly;lx+=ox*kp;ly+=oy*kp;
        /* it leans toward where it is heading, and rocks gently at rest */
        var kt=1-Math.exp(-6*dt);
        tx+=((reduce?0:ox*1.5)-tx)*kt;ty+=((reduce?0:oy*1.2)-ty)*kt;
        var rock=reduce?0:Math.sin(el*.7)*.07;
        var R=rot(rock+tx+(hover?nx*.18:0),Math.max(-1.2,Math.min(1.2,-ty*1+(reduce?0:Math.sin(el*.5)*.05)+(hover?-ny*.18:0)))),RT=tr(R);
        var s=Math.min(.74*aspect,.92)*halfFrame;                  /* lens diameter is 74% of the card width */
        var bob=reduce?0:Math.sin(el*1.6)*.02;
        var cx=lx*halfFrame*aspect,cy=ly*halfFrame+bob;
        var cu=lx*.5+.5,cv=ly*.5+.5;
        gl.viewport(0,0,vw,vh);gl.disable(gl.BLEND);gl.clear(gl.COLOR_BUFFER_BIT);gl.bindBuffer(gl.ARRAY_BUFFER,buf);
        gl.useProgram(pp);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,plateTex);
        gl.uniform1i(U(pp,'uPlate'),0);gl.uniform2f(U(pp,'uRes'),vw,vh);
        gl.uniform3f(U(pp,'uSh'),cu+.018,cv-.03,s/halfFrame*.5);
        var a=gl.getAttribLocation(pp,'aPos');gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,2,gl.FLOAT,false,0,0);gl.drawArrays(gl.TRIANGLES,0,3);
        gl.useProgram(gp);gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
        gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,plateTex);gl.uniform1i(U(gp,'uPlate'),0);
        gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,envTex);gl.uniform1i(U(gp,'uEnv'),1);
        gl.uniform2f(U(gp,'uRes'),vw,vh);gl.uniform1f(U(gp,'uAspect'),aspect);gl.uniform1f(U(gp,'uTanHalf'),Math.tan(FOV/2));
        gl.uniformMatrix3fv(U(gp,'uRot'),false,R);gl.uniformMatrix3fv(U(gp,'uRotT'),false,RT);
        gl.uniform3f(U(gp,'uCenter'),cx,cy,-CAM);gl.uniform1f(U(gp,'uScale'),s);gl.uniform2f(U(gp,'uCenterUv'),cu,cv);
        gl.uniform1f(U(gp,'uDisp'),.035);gl.uniform1f(U(gp,'uFrost'),.12);
        var b2=gl.getAttribLocation(gp,'aPos');gl.enableVertexAttribArray(b2);gl.vertexAttribPointer(b2,2,gl.FLOAT,false,0,0);gl.drawArrays(gl.TRIANGLES,0,3);
      }
      host.dataset.gl='1';
      requestAnimationFrame(frame);
    }
  }
  try{initGlass()}catch(err){console.warn('glass lens unavailable',err)}
})();
