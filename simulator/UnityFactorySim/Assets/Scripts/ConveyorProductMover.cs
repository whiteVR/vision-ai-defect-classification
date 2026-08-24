using UnityEngine;

public sealed class ConveyorProductMover : MonoBehaviour
{
    public Transform startPoint;
    public Transform endPoint;
    public float speedMetersPerSecond = 0.2f;
    public bool placeAtStartOnPlay = true;
    public bool loop = true;

    void Start()
    {
        if (placeAtStartOnPlay && startPoint != null)
        {
            transform.position = startPoint.position;
        }
    }

    void Update()
    {
        if (startPoint == null || endPoint == null)
        {
            return;
        }

        transform.position = Vector3.MoveTowards(
            transform.position,
            endPoint.position,
            speedMetersPerSecond * Time.deltaTime
        );

        if (!HasReachedEnd())
        {
            return;
        }

        if (loop)
        {
            transform.position = startPoint.position;
        }
        else
        {
            enabled = false;
        }
    }

    bool HasReachedEnd()
    {
        return Vector3.Distance(transform.position, endPoint.position) <= 0.001f;
    }
}

