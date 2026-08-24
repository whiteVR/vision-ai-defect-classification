using System.Collections;
using UnityEngine;

public sealed class DiverterActuator : MonoBehaviour
{
    public float pushDistanceMeters = 0.35f;
    public float responseSeconds = 0.05f;

    public void Divert(ProductUnit product)
    {
        StartCoroutine(PushLeft(product));
    }

    IEnumerator PushLeft(ProductUnit product)
    {
        if (product == null)
        {
            yield break;
        }

        var start = product.transform.position;
        var target = start + Vector3.left * pushDistanceMeters;
        var elapsed = 0f;

        while (elapsed < responseSeconds)
        {
            elapsed += Time.deltaTime;
            var ratio = Mathf.Clamp01(elapsed / responseSeconds);
            product.transform.position = Vector3.Lerp(start, target, ratio);
            yield return null;
        }
    }
}

