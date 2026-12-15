"""Handle redundant desktop proxy settings in RealSG child processes."""
import os
from urllib.request import getproxies_environment


def child_environment():
    """Keep both explicit web proxies and omit an unusable SOCKS fallback."""
    env = os.environ.copy()
    proxies = getproxies_environment()
    if (proxies.get('all', '').lower().startswith('socks://')
            and all(proxies.get(key, '').lower().startswith(('http://', 'https://'))
                    for key in ('http', 'https'))):
        env = {k: v for k, v in env.items() if k.lower() != 'all_proxy'}
    return env
