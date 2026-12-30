# Putting the site on feed.peterparker.ca

The site is two static pages with no backend. `.github/workflows/site.yml` builds them with
`lede site build`, which fills every number from `manifests/results`, and uploads them on every
push to `main` that changes the pages, the results or the code that reads them. To build and look
at it locally:

```
uv run lede site build
python -m http.server 8619 -d site/out
```

## 1. The app (done 2026-12-29)

`feed-peterparker-ca` in resource group `rg-portfolio-2`, East US 2, on the Free plan, served at
`red-smoke-0c11e820f.6.azurestaticapps.net`. It has no deployment source: this repository's own
workflow does the upload.

## 2. The deploy token and the switch (done 2026-12-29)

The token goes from the Azure CLI straight into GitHub's secret store, never on screen or in a
file. The token alone is enough to publish to the site.

```powershell
az staticwebapp secrets list --name feed-peterparker-ca --resource-group rg-portfolio-2 `
  --subscription "PAP-POCs 2" --query properties.apiKey -o tsv |
  gh secret set AZURE_STATIC_WEB_APPS_API_TOKEN --repo Peter-A-P/feed-ranking

gh variable set SITE --body on --repo Peter-A-P/feed-ranking
```

While `SITE` is anything but `on`, the workflow skips.

## 3. The DNS record, at Cloudflare (done 2026-12-29)

| Type | Name | Target | Proxy status | TTL |
|---|---|---|---|---|
| CNAME | `feed` | `red-smoke-0c11e820f.6.azurestaticapps.net` | **DNS only** | Auto |

It must be DNS only: a proxied record hides the target, so Azure cannot validate it or issue the
certificate. Then:

```powershell
az staticwebapp hostname set --name feed-peterparker-ca --resource-group rg-portfolio-2 `
  --hostname feed.peterparker.ca --subscription "PAP-POCs 2"
```
