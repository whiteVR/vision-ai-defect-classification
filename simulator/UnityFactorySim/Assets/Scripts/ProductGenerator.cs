using UnityEngine;
using UnityEngine.Networking;
using System.Collections;

public sealed class ProductGenerator : MonoBehaviour
{
    public ProductUnit productPrefab;
    public float spawnIntervalSeconds = 1.5f;
    public float conveyorSpeedMetersPerSecond = 0.2f;
    public string apiBaseUrl = "http://127.0.0.1:8000";

    int sequence;
    float elapsed;
    readonly string[] defectHints = { "good", "good", "good", "bent", "color", "flip", "scratch" };

    void Update()
    {
        elapsed += Time.deltaTime;
        if (elapsed < spawnIntervalSeconds)
        {
            return;
        }

        elapsed = 0f;
        SpawnProduct();
    }

    void SpawnProduct()
    {
        if (productPrefab == null)
        {
            Debug.LogWarning("ProductGenerator.productPrefab is not assigned.");
            return;
        }

        sequence += 1;
        var product = Instantiate(productPrefab, transform.position, transform.rotation);
        var hint = defectHints[sequence % defectHints.Length];
        product.imageId = $"unity_metal_nut_{sequence:D4}_{hint}";
        product.defectTypeHint = hint;
        product.speedMetersPerSecond = conveyorSpeedMetersPerSecond;
        StartCoroutine(ReportSpawn(product.imageId));
    }

    IEnumerator ReportSpawn(string imageId)
    {
        var json = JsonUtility.ToJson(new SpawnRequest { image_id = imageId });
        using var request = new UnityWebRequest($"{apiBaseUrl}/api/spawn", "POST");
        request.uploadHandler = new UploadHandlerRaw(System.Text.Encoding.UTF8.GetBytes(json));
        request.downloadHandler = new DownloadHandlerBuffer();
        request.SetRequestHeader("Content-Type", "application/json");
        yield return request.SendWebRequest();

        if (request.result != UnityWebRequest.Result.Success)
        {
            Debug.LogWarning($"Spawn report failed: {request.error}");
        }
    }
}

[System.Serializable]
public sealed class SpawnRequest
{
    public string image_id;
}

