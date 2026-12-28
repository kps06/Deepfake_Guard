/**
 * DeepGuard AI — Cloudflare Worker Proxy for Sightengine (genai + deepfake)
 * Keeps your Sightengine API_USER and API_SECRET hidden on Cloudflare's edge.
 *
 * Setup (Free Cloudflare Workers tier):
 *   1. Create a Worker at https://dash.cloudflare.com -> Workers & Pages
 *   2. Paste this file into the Worker editor and Deploy.
 *   3. Go to Worker Settings -> Variables and Secrets -> Add:
 *        SIGHTENGINE_USER   = <your api_user>
 *        SIGHTENGINE_SECRET = <your api_secret>
 *   4. Paste your Worker URL (e.g. https://deepguard-api.yourname.workers.dev)
 *      into DeepGuard AI -> Cloud AI Settings.
 */

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type',
};

export default {
  async fetch(request, env) {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (request.method !== 'POST') {
      return Response.json({ error: 'Use POST with multipart/form-data.' }, { status: 405, headers: CORS_HEADERS });
    }

    if (!env.SIGHTENGINE_USER || !env.SIGHTENGINE_SECRET) {
      return Response.json(
        { error: 'Worker missing SIGHTENGINE_USER or SIGHTENGINE_SECRET environment variables.' },
        { status: 500, headers: CORS_HEADERS }
      );
    }

    try {
      const form = await request.formData();
      const media = form.get('media');
      const kind = form.get('kind') === 'video' ? 'video' : 'image';

      if (!media) {
        return Response.json({ error: 'Missing "media" file field.' }, { status: 400, headers: CORS_HEADERS });
      }

      const out = new FormData();
      out.append('media', media);
      out.append('models', 'genai,deepfake');
      out.append('api_user', env.SIGHTENGINE_USER);
      out.append('api_secret', env.SIGHTENGINE_SECRET);

      const endpoint = kind === 'video'
        ? 'https://api.sightengine.com/1.0/video/check-sync.json'
        : 'https://api.sightengine.com/1.0/check.json';

      const upstream = await fetch(endpoint, { method: 'POST', body: out });
      const data = await upstream.json();

      return Response.json(data, { status: upstream.status, headers: CORS_HEADERS });
    } catch (err) {
      return Response.json({ error: err.message || 'Proxy error' }, { status: 500, headers: CORS_HEADERS });
    }
  },
};
