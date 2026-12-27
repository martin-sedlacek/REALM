"""Wire clients for policy servers with their own protocols, one module per server family.

Each module speaks only its server's protocol (transport, request encoding, reply decoding); REALM's
adapters in ``realm.inference`` turn observations into requests and replies into actions. Nothing here
imports REALM. Import the module of the server in use: this package imports none of them eagerly.
"""
