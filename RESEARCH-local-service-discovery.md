# Local Service Discovery for Voice Assistant
## Edge Devices → Jetson Orin Nano Server on Home Network

---

## 1. mDNS / Bonjour / Avahi

### How It Works

mDNS (Multicast DNS) allows devices to resolve hostnames and discover services on a local network **without a central DNS server**. It operates on UDP port 5353 using multicast address `224.0.0.251`.

The combined stack is called **mDNS-SD** (mDNS + DNS-based Service Discovery):
- **mDNS** handles **name resolution** — maps `jetson-assistant.local` → `192.168.1.50`
- **DNS-SD** handles **service discovery** — "I am a voice-assistant service on port 8080"

Platform names for the same thing:
- **Apple**: Bonjour (built into macOS/iOS)
- **Linux**: Avahi (pre-installed on Ubuntu/Jetson)
- **Windows**: Built-in since Windows 10

### Python Library: `zeroconf`

The `python-zeroconf` library is the standard pure-Python implementation. Install with:

```bash
pip install zeroconf
```

**Server side (Jetson — advertise the service):**

```python
import socket
from zeroconf import ServiceInfo, Zeroconf

def get_local_ip():
    """Get the actual LAN IP, not 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()

def register_service():
    local_ip = get_local_ip()
    
    info = ServiceInfo(
        type_="_voice-assistant._tcp.local.",
        name="JetsonAssistant._voice-assistant._tcp.local.",
        addresses=[socket.inet_aton(local_ip)],
        port=8080,
        properties={
            "version": "1.0",
            "model": "jetson-orin-nano",
            "api": "grpc",           # or "websocket", "http"
        },
        server="jetson-assistant.local.",
    )

    zc = Zeroconf()
    zc.register_service(info)
    return zc, info  # Keep references alive
```

**Client side (MacBook / smart speaker — discover the server):**

```python
import socket
from zeroconf import ServiceBrowser, ServiceListener, Zeroconf

class AssistantDiscovery(ServiceListener):
    def __init__(self):
        self.server_ip = None
        self.server_port = None
        self.properties = {}
    
    def add_service(self, zc, type_, name):
        info = zc.get_service_info(type_, name)
        if info:
            self.server_ip = socket.inet_ntoa(info.addresses[0])
            self.server_port = info.port
            self.properties = {
                k.decode(): v.decode() 
                for k, v in info.properties.items()
            }
            print(f"Found server at {self.server_ip}:{self.server_port}")
    
    def update_service(self, zc, type_, name):
        # Server re-announced (possibly new IP)
        self.add_service(zc, type_, name)
    
    def remove_service(self, zc, type_, name):
        self.server_ip = None
        print("Server went offline")

# Usage
zc = Zeroconf()
listener = AssistantDiscovery()
browser = ServiceBrowser(zc, "_voice-assistant._tcp.local.", listener)
# listener.server_ip will be populated when found
```

### Key Details

| Aspect | Detail |
|--------|--------|
| Service type naming | `_voice-assistant._tcp.local.` (custom, unregistered is fine for home use) |
| Properties (TXT records) | Key-value metadata; max 255 bytes per value |
| Discovery speed | Typically < 2 seconds on same subnet |
| Background operation | `ServiceBrowser` runs in a background thread |
| Cleanup | Always call `zc.unregister_service(info)` and `zc.close()` |

### Reliability on Different Networks

**Works well:**
- Simple flat home networks (single router, single subnet)
- Wired Ethernet connections
- macOS (Bonjour is native and highly reliable)

**Can be problematic:**
- **WiFi with client isolation** — some routers block multicast between wireless clients
- **Cross-subnet/VLAN** — mDNS packets have TTL=1, routers drop them by design
- **WiFi multicast efficiency** — multicast is sent at lowest data rate (1-6 Mbps), can cause airtime congestion on busy networks
- **Packet loss** — multicast has no ACK mechanism; packets can be silently lost on congested WiFi
- **Mesh/repeater setups** — some consumer mesh systems don't forward multicast reliably

**Mitigations:**
- Ensure "Client Isolation" is OFF on your router
- Enable IGMP Snooping if available (converts multicast → unicast at AP level)
- If using VLANs, run Avahi with `enable-reflector=yes`
- For critical reliability, combine mDNS with a fallback (see Section 4)

---

## 2. Static IP vs DHCP

### Option A: DHCP Reservation (Recommended)

Configure your router to always assign the same IP to the Jetson based on its MAC address. This is the best balance of convenience and reliability.

**Steps:**
1. Find Jetson's MAC: `ip link show eth0` (or `wlan0` for WiFi)
2. In router admin (usually `192.168.1.1`):
   - Go to DHCP settings → Address Reservation
   - Add entry: MAC `xx:xx:xx:xx:xx:xx` → IP `192.168.1.50`
3. Reboot Jetson or renew lease: `sudo dhclient -r && sudo dhclient`

**Pros:** Router manages everything; works if you swap the Jetson hardware; no manual network config on the device.

### Option B: Static IP on Jetson

Edit `/etc/netplan/01-netcfg.yaml` (Ubuntu-based Jetson):

```yaml
network:
  version: 2
  renderer: networkd
  ethernets:
    eth0:
      dhcp4: no
      addresses:
        - 192.168.1.50/24
      routes:
        - to: default
          via: 192.168.1.1
      nameservers:
        addresses: [192.168.1.1, 8.8.8.8]
```

Apply with: `sudo netplan apply`

**Pros:** No dependency on router config.  
**Cons:** Must avoid conflicts manually; if you change routers, you may need to reconfigure.

### Option C: Hostname Resolution (`.local`)

If Avahi is running on the Jetson (it is by default on Ubuntu), any device on the network can reach it via:

```
jetson-assistant.local
```

This works on macOS (Bonjour) and Linux (Avahi) natively. Windows 10+ also supports `.local` resolution.

**Set the hostname on Jetson:**
```bash
sudo hostnamectl set-hostname jetson-assistant
```

**Recommendation:** Use DHCP reservation + hostname. mDNS provides the discovery mechanism, but having a stable IP is a safety net for when mDNS is flaky.

---

## 3. Service Discovery Protocol Comparison

### mDNS-SD vs SSDP (UPnP)

| Feature | mDNS-SD (Bonjour/Avahi) | SSDP (UPnP) |
|---------|------------------------|--------------|
| Standard | IETF RFC 6762 & 6763 | UPnP Forum / ISO (legacy) |
| Format | Binary (DNS packets) — efficient | Text-based (HTTP over UDP) — bulky |
| Port | 5353 (224.0.0.251) | 1900 (239.255.255.250) |
| Primary users | Apple HomeKit, Matter, Google Home, AirPrint | DLNA, Roku, Sonos, older Smart TVs |
| Metadata | Structured TXT records (key-value) | XML-based device descriptions |
| Security | Generally safer; local-link scoped | Known DDoS reflection vulnerabilities |
| Conflict resolution | Built-in name conflict handling | None |
| Python library | `zeroconf` (mature, well-maintained) | `ssdpy` or manual (less mature) |

### Recommendation: **mDNS-SD**

Reasons:
1. **Industry standard** — Matter, HomeKit, Google Home all use it
2. **Native OS support** — works out-of-box on macOS, Linux, Windows 10+
3. **Simpler** — `zeroconf` library handles everything in ~20 lines
4. **Efficient** — binary protocol, less network chatter
5. **Better Python ecosystem** — `python-zeroconf` is actively maintained with good async support
6. **Structured properties** — TXT records let you advertise API version, capabilities, etc.

SSDP is only worth considering if you need compatibility with DLNA media players.

---

## 4. Implementation Pattern

### Recommended Architecture

```
┌─────────────────────────────────────────────┐
│              Jetson Orin Nano                │
│                                             │
│  ┌─────────────┐    ┌───────────────────┐   │
│  │ mDNS Service│    │  Voice Assistant  │   │
│  │ Announcer   │    │  API Server       │   │
│  │ (zeroconf)  │    │  (FastAPI/gRPC)   │   │
│  └─────────────┘    └───────────────────┘   │
│        ↓ multicast         ↑ TCP            │
└────────┼───────────────────┼────────────────┘
         │     LAN           │
┌────────┼───────────────────┼────────────────┐
│        ↓                   │                │
│  ┌─────────────┐    ┌─────┴─────────────┐   │
│  │ mDNS Browser│───→│ API Client        │   │
│  │ (discover)  │    │ (connect)         │   │
│  └─────────────┘    └───────────────────┘   │
│           Client (MacBook / Speaker)        │
└─────────────────────────────────────────────┘
```

### Discovery Flow

```
1. SERVER STARTUP
   ├── Start API server on port 8080
   ├── Register mDNS service: _voice-assistant._tcp.local.
   │   └── TXT: version=1.0, api=websocket, model=orin-nano
   └── Begin accepting connections

2. CLIENT STARTUP
   ├── Start mDNS browser for _voice-assistant._tcp.local.
   ├── If found within 5s:
   │   └── Connect to discovered IP:port
   ├── If NOT found within 5s:
   │   ├── Try cached address from last successful connection
   │   ├── Try hostname: jetson-assistant.local:8080
   │   ├── Try hardcoded fallback: 192.168.1.50:8080
   │   └── Prompt user for manual IP entry
   └── Establish connection + start health checks

3. ONGOING
   ├── Client sends heartbeat every 15s
   ├── If 3 heartbeats missed → connection lost
   ├── Trigger reconnection with same discovery cascade
   └── mDNS browser stays active → detects IP changes
```

### Handling Server IP Changes

The `ServiceBrowser` stays active in the background. If the Jetson gets a new IP (router reboot, etc.):
1. Avahi/zeroconf on Jetson re-announces with new IP
2. Client's `update_service` callback fires
3. Client reconnects to new address

### Fallback Chain (Client)

```python
import json
import asyncio
from pathlib import Path

CACHE_FILE = Path.home() / ".voice-assistant-cache.json"

async def discover_server(timeout=5.0):
    """Multi-strategy server discovery with fallback chain."""
    
    # Strategy 1: mDNS discovery
    server = await mdns_discover(timeout=timeout)
    if server:
        cache_server(server)
        return server
    
    # Strategy 2: Cached address from last successful connection
    cached = load_cached_server()
    if cached and await ping_server(cached):
        return cached
    
    # Strategy 3: Hostname resolution
    hostname_server = {"host": "jetson-assistant.local", "port": 8080}
    if await ping_server(hostname_server):
        cache_server(hostname_server)
        return hostname_server
    
    # Strategy 4: Well-known static IP
    static_server = {"host": "192.168.1.50", "port": 8080}
    if await ping_server(static_server):
        cache_server(static_server)
        return static_server
    
    # Strategy 5: User configuration
    return load_user_config()

def cache_server(server):
    CACHE_FILE.write_text(json.dumps(server))

def load_cached_server():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    return None
```

---

## 5. Security on Local Network

### Threat Model for a Home Voice Assistant

| Threat | Likelihood | Impact |
|--------|-----------|--------|
| Random internet attacker | **None** (not exposed) | N/A |
| Neighbor on same WiFi | **Very low** (requires WiFi password) | Medium |
| Compromised IoT device on LAN | **Low-Medium** | Medium |
| Physical access to network | **Low** | High |

### Minimum Viable Security (Recommended)

For a home voice assistant where the Jetson and clients are on the same trusted network:

**1. API Key Authentication (Required)**
```python
# Server: FastAPI example
from fastapi import Header, HTTPException

API_KEY = "your-random-32-char-key-here"  # from env var

async def verify_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401)
```

- Generate a random key: `python -c "import secrets; print(secrets.token_urlsafe(32))"`
- Store in environment variable on both server and client
- Send as `Authorization: Bearer <key>` or custom header
- Prevents casual snooping and unauthorized access from other LAN devices

**2. TLS Encryption (Recommended but not critical)**

For a home network, TLS is **nice-to-have** but adds complexity:

| Approach | Effort | When to Use |
|----------|--------|-------------|
| No TLS (HTTP) | Zero | Prototyping; wired-only network |
| Self-signed cert | Low | Good enough for home; suppress warnings in client |
| Private CA (mkcert) | Medium | If you want clean TLS without browser warnings |

**Self-signed cert setup (simplest):**
```bash
# On Jetson, generate cert
openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem \
  -days 3650 -nodes -subj "/CN=jetson-assistant.local"
```

**Pragmatic take:** If all traffic is on your home LAN and you use an API key, skipping TLS is acceptable for a personal project. The API key prevents unauthorized access; the lack of TLS means someone who has already compromised your WiFi could theoretically sniff the traffic — a very low probability scenario for a home network.

**3. What's Overkill for Home Network**
- OAuth2 / OpenID Connect
- Certificate pinning
- mTLS (mutual TLS)
- JWT tokens with rotation
- Rate limiting (unless you're worried about a rogue client flooding the server)

### Recommended Minimum

```
✅ API key in header (prevents unauthorized access)
✅ Key stored in env var, not hardcoded
✅ Server binds to LAN interface only (not 0.0.0.0 if possible)
⬜ Self-signed TLS (add later if you want)
❌ OAuth2, mTLS, JWT — skip for home use
```

---

## 6. Connection Management

### Health Checks / Heartbeat

Two approaches depending on transport:

**WebSocket (preferred for voice assistant — bidirectional, low latency):**
```python
# Built-in: websockets library handles ping/pong automatically
import websockets

# Server
async def handler(websocket):
    # ping_interval=20 sends WebSocket ping every 20s
    # ping_timeout=20 closes connection if pong not received
    async for message in websocket:
        await process(message)

server = await websockets.serve(
    handler, "0.0.0.0", 8080,
    ping_interval=20,
    ping_timeout=20,
)

# Client: automatic ping/pong with reconnection
async for ws in websockets.connect(
    f"ws://{server_ip}:{server_port}/ws",
    ping_interval=20,
    ping_timeout=20,
    additional_headers={"Authorization": f"Bearer {API_KEY}"},
):
    try:
        async for msg in ws:
            handle(msg)
    except websockets.ConnectionClosed:
        continue  # auto-reconnects with backoff
```

**HTTP (simpler, for request/response pattern):**
```python
# Client-side health check
async def health_check_loop(base_url, interval=15):
    consecutive_failures = 0
    while True:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{base_url}/health", timeout=5
                ) as resp:
                    if resp.status == 200:
                        consecutive_failures = 0
                    else:
                        consecutive_failures += 1
        except Exception:
            consecutive_failures += 1
        
        if consecutive_failures >= 3:
            trigger_reconnection()
            consecutive_failures = 0
        
        await asyncio.sleep(interval)
```

### Automatic Reconnection

```python
class ResilientConnection:
    """Client connection with automatic reconnection."""
    
    def __init__(self, discover_fn):
        self.discover_fn = discover_fn
        self.ws = None
        self.connected = asyncio.Event()
        self._retries = 0
        self._max_retries = 10
    
    async def connect(self):
        while self._retries < self._max_retries:
            try:
                server = await self.discover_fn()
                if not server:
                    raise ConnectionError("Server not found")
                
                uri = f"ws://{server['host']}:{server['port']}/ws"
                self.ws = await websockets.connect(
                    uri, ping_interval=20, ping_timeout=20
                )
                self._retries = 0
                self.connected.set()
                return
                
            except Exception as e:
                self._retries += 1
                # Exponential backoff: 1s, 2s, 4s, 8s... max 60s
                wait = min(60, 2 ** self._retries) + random.uniform(0, 1)
                await asyncio.sleep(wait)
        
        raise ConnectionError(f"Failed after {self._max_retries} attempts")
    
    async def send(self, data):
        await self.connected.wait()
        try:
            await self.ws.send(data)
        except websockets.ConnectionClosed:
            self.connected.clear()
            await self.connect()
            await self.ws.send(data)
```

### Multiple Clients → One Server

```python
# Server-side client management
class ClientManager:
    def __init__(self):
        self.clients: dict[str, websockets.WebSocketServerProtocol] = {}
        self.priorities: dict[str, int] = {}  # lower = higher priority
    
    async def register(self, websocket, client_id, priority=10):
        self.clients[client_id] = websocket
        self.priorities[client_id] = priority
    
    async def unregister(self, client_id):
        self.clients.pop(client_id, None)
        self.priorities.pop(client_id, None)
    
    def get_active_client(self):
        """Return highest-priority connected client."""
        if not self.clients:
            return None
        return min(self.clients.keys(), key=lambda k: self.priorities[k])
    
    async def broadcast(self, message):
        """Send to all connected clients."""
        disconnected = []
        for client_id, ws in self.clients.items():
            try:
                await ws.send(message)
            except websockets.ConnectionClosed:
                disconnected.append(client_id)
        for cid in disconnected:
            await self.unregister(cid)

# Server handler
manager = ClientManager()

async def handler(websocket):
    client_id = websocket.request_headers.get("X-Client-Id", str(id(websocket)))
    priority = int(websocket.request_headers.get("X-Priority", "10"))
    
    await manager.register(websocket, client_id, priority)
    try:
        async for message in websocket:
            # Process: only the active (highest priority) client
            # gets assistant responses, others get status updates
            if client_id == manager.get_active_client():
                response = await process_voice(message)
                await websocket.send(response)
            else:
                await websocket.send('{"status": "queued"}')
    finally:
        await manager.unregister(client_id)
```

### Client Priority/Arbitration

Simple priority scheme for a voice assistant:

| Client Type | Priority | Behavior |
|-------------|----------|----------|
| Active voice session | 1 (highest) | Currently speaking/listening |
| Smart speaker (always-on) | 5 | Wake-word detected |
| MacBook app | 10 | Manual activation |
| Mobile phone | 15 | Lowest priority |

When a higher-priority client connects or activates:
1. Server notifies lower-priority client: `{"event": "preempted", "by": "smart-speaker"}`
2. Lower-priority client goes to standby
3. When higher-priority client disconnects, next in line resumes

---

## 7. Complete Recommended Architecture

### Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Discovery | mDNS-SD via `python-zeroconf` | Zero-config, native OS support, industry standard |
| Transport | WebSocket (`websockets` library) | Bidirectional, low latency, built-in heartbeat |
| API | JSON messages over WebSocket | Simple, flexible, easy to debug |
| Auth | API key in header | Minimal overhead, sufficient for home network |
| Fallback | Cached IP → hostname → static IP | Handles mDNS failures gracefully |

### Server Startup Sequence (Jetson)

```python
async def main():
    # 1. Start voice assistant API
    server = await websockets.serve(handler, "0.0.0.0", 8080)
    
    # 2. Advertise via mDNS
    zc, info = register_mdns_service()
    
    # 3. Run until shutdown
    try:
        await asyncio.Future()  # run forever
    finally:
        zc.unregister_service(info)
        zc.close()
        server.close()
```

### Client Startup Sequence

```python
async def main():
    # 1. Discover server (mDNS → cache → hostname → static IP)
    server = await discover_server(timeout=5.0)
    
    # 2. Connect with resilient wrapper
    conn = ResilientConnection(discover_server)
    await conn.connect()
    
    # 3. Run voice assistant client
    await voice_client_loop(conn)
```

### File/Config Structure

```
jetson-assistant/
├── server/
│   ├── main.py              # API server + mDNS registration
│   ├── discovery.py          # mDNS service registration
│   ├── client_manager.py     # Multi-client handling
│   └── .env                  # API_KEY=<random-key>
├── client/
│   ├── main.py              # Client app
│   ├── discovery.py          # mDNS browser + fallback chain
│   ├── connection.py         # Resilient WebSocket connection
│   └── .env                  # API_KEY=<same-key>
└── config.yaml               # Optional manual overrides
    # server_host: 192.168.1.50
    # server_port: 8080
```

---

## Summary Decision Matrix

| Question | Answer |
|----------|--------|
| Discovery protocol? | **mDNS-SD** via `python-zeroconf` |
| Service type? | `_voice-assistant._tcp.local.` |
| IP management? | **DHCP reservation** + mDNS hostname |
| Transport? | **WebSocket** for voice (bidirectional, low latency) |
| Auth? | **API key** in header |
| TLS? | Skip initially; add self-signed later if desired |
| Heartbeat? | WebSocket ping/pong (20s interval) |
| Reconnection? | Exponential backoff with jitter |
| Multi-client? | Priority-based arbitration |
| Fallback? | mDNS → cached IP → hostname.local → static IP → manual |
