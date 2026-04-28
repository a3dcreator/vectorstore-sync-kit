## Examples

This folder contains a tiny, self-contained knowledgebase you can index into Pinecone.

### 1) Set environment variables

In PowerShell:

```powershell
$env:OPENAI_API_KEY="..."
$env:PINECONE_API_KEY="..."
$env:PINECONE_INDEX="your-index-name"
```

### 2) Sync the example KB

From the repo root:

```powershell
Set-Location C:\dev\vectorstore-sync-kit
vssync sync --manifest examples\example_kb\KB\manifest.json --delete-all
```

### 3) Query

```powershell
vssync query --namespace products --question "even number of candle holes spacing"
```

